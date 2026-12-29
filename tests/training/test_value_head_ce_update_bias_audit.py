from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/value_head_ce_update_bias_audit")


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


def test_ce_update_bias_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_from_100_audit.json",
        "slowtar_fix_audit.json",
        "dataset_usage_audit.json",
        "twohot_bins_audit.json",
        "group_update_bias.csv",
        "bin_mass_movement_by_group.csv",
        "sample_probability_movement.csv",
        "ce_raw_outcome_comparison.csv",
        "gradient_bias_attribution.csv",
        "ce_update_bias_diagnosis.json",
        "hard_error_summary.json",
        "raw_prediction_mean_by_update.png",
        "raw_mae_by_update.png",
        "target_bin_probability_by_update.png",
        "expected_bin_by_update.png",
    ):
        assert (RUN_DIR / name).exists(), name


def test_ce_update_bias_resumes_step100_and_runs_only_10_updates() -> None:
    manifest = _json("run_manifest.json")
    resume = _json("resume_from_100_audit.json")
    assert manifest["resumed_global_step"] == 100
    assert manifest["resumed_from_checkpoint"].endswith("value_stack_joint_smoke_100/final_checkpoint")
    assert resume["ready_to_resume_from_step_100"] is True
    assert manifest["fixed_target_updates"] == 10
    assert manifest["snapshot_updates"] == [0, 1, 2, 5, 10]
    assert manifest["ready_for_longer_training"] is False
    assert manifest["seed100_accessed"] is False
    assert manifest["sumo_accessed"] is False


def test_ce_update_bias_keeps_only_slowtar_false_single_factor() -> None:
    audit = _json("slowtar_fix_audit.json")
    assert audit["original_slowtar"] is True
    assert audit["effective_slowtar"] is False
    assert audit["all_other_tracked_parameters_unchanged"] is True
    effective = yaml.safe_load((RUN_DIR / "effective_config.yaml").read_text(encoding="utf-8"))
    stage = effective["stages"]["value_head_ce_update_bias_audit"]
    assert stage["value_stack"]["slowtar"] is False
    assert stage["world_model_trainable"] is False
    assert stage["tactical_actor_trainable"] is False
    assert stage["motion_actor_trainable"] is False
    assert stage["slow_value_trainable"] is False
    assert "raw_MAE_loss" in stage["forbidden_changes"]


def test_ce_update_bias_records_systematic_downward_prediction_shift() -> None:
    diagnosis = _json("ce_update_bias_diagnosis.json")
    assert diagnosis["prediction_mean_shift_train"] < 0
    assert diagnosis["prediction_mean_shift_validation"] < 0
    assert diagnosis["validation_ce_delta"] < 0
    assert diagnosis["validation_raw_mae_delta"] > 0
    assert diagnosis["target_bin_probability_up_but_mass_moves_lower"] is True


def test_target_bin_probability_increases_while_expected_bin_moves_lower() -> None:
    row = _row("bin_mass_movement_by_group.csv", update="10", split="validation_seed42", group="all_samples")
    assert float(row["target_bin_probability_delta"]) > 0
    assert float(row["probability_center_of_mass_delta"]) < 0
    assert float(row["below_target_probability_delta"]) > 0
    assert float(row["above_target_probability_delta"]) < 0


def test_ce_improved_raw_worsened_samples_are_recorded() -> None:
    bad = _row("ce_raw_outcome_comparison.csv", split="validation_seed42", outcome="ce_improved_raw_worsened")
    good = _row("ce_raw_outcome_comparison.csv", split="validation_seed42", outcome="ce_improved_raw_improved")
    assert int(bad["sample_count"]) > int(good["sample_count"])
    assert float(bad["sample_ratio"]) > 0.75
    assert float(bad["delta_ce_mean"]) < 0
    assert float(bad["delta_raw_abs_error_mean"]) > 0
    assert float(good["delta_raw_abs_error_mean"]) < 0


def test_gradient_attribution_identifies_downward_groups() -> None:
    diagnosis = _json("ce_update_bias_diagnosis.json")
    assert diagnosis["strongest_downward_gradient_group"] in {
        "target_negative",
        "prediction_over_target",
        "G1_abs_target_lt_0_1",
        "all_samples",
    }
    all_row = _row("gradient_bias_attribution.csv", split="train", group="all_samples")
    assert all_row["predicted_direction"] == "down"
    assert float(all_row["probe_delta_raw_prediction_mean_full_batch"]) < 0


def test_ce_update_bias_hard_errors_zero() -> None:
    hard = _json("hard_error_summary.json")["hard_error_counts"]
    assert hard["world_model_parameter_update_count"] == 0
    assert hard["actor_parameter_update_count"] == 0
    assert hard["slow_value_update_count"] == 0
    assert hard["normalization_update_count"] == 0
    assert hard["seed42_gradient_access_count"] == 0
    assert hard["seed100_access_count"] == 0
    assert hard["sumo_access_count"] == 0
    assert hard["cpu_fallback_count"] == 0
    assert all(value == 0 for value in hard.values())
