from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/value_loss_magnitude_bucket_weighting_diagnosis")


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


def test_magnitude_bucket_weighting_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_from_100_audit.json",
        "slowtar_fix_audit.json",
        "dataset_usage_audit.json",
        "twohot_bins_audit.json",
        "weighting_condition_audit.csv",
        "bucket_weight_audit.csv",
        "fixed_target_snapshot_summary.csv",
        "fixed_target_bucket_replay.csv",
        "ce_vs_raw_mae_gradient_alignment.csv",
        "bucket_weighting_diagnosis.json",
        "hard_error_summary.json",
        "near_zero_validation_raw_mae_by_condition.png",
        "bucket_weighted_loss_contribution.png",
    ):
        assert (RUN_DIR / name).exists(), name


def test_magnitude_bucket_weighting_resumes_step100_and_stays_single_factor() -> None:
    manifest = _json("run_manifest.json")
    resume = _json("resume_from_100_audit.json")
    assert manifest["resumed_global_step"] == 100
    assert manifest["resumed_from_checkpoint"].endswith("value_stack_joint_smoke_100/final_checkpoint")
    assert resume["ready_to_resume_from_step_100"] is True
    assert manifest["fixed_target_updates_per_condition"] == 10
    assert manifest["snapshot_updates"] == [0, 1, 2, 5, 10]
    assert manifest["all_conditions_resume_independently_from_same_step100_checkpoint"] is True
    assert manifest["twohot_encode_decode_value_head_unchanged"] is True
    assert manifest["raw_mae_formal_training_loss_added"] is False
    assert manifest["ready_for_longer_training"] is False
    assert manifest["seed100_accessed"] is False


def test_magnitude_bucket_weighting_uses_slowtar_false_without_other_training_changes() -> None:
    effective = yaml.safe_load((RUN_DIR / "effective_config.yaml").read_text(encoding="utf-8"))
    stage = effective["stages"]["value_loss_magnitude_bucket_weighting_diagnosis"]
    assert stage["value_stack"]["slowtar"] is False
    assert stage["single_factor_condition"] == "raw-target magnitude bucket weighting on two-hot value CE only"
    assert "learning_rate" in stage["forbidden_changes"]
    assert "raw_MAE_training_loss" in stage["forbidden_changes"]


def test_weight_audit_reduces_near_zero_loss_without_large_value_gradient_dominance() -> None:
    baseline = _row("weighting_condition_audit.csv", condition="A_baseline")
    balanced = _row("weighting_condition_audit.csv", condition="B_bucket_balanced")
    mild = _row("weighting_condition_audit.csv", condition="C_mild")
    assert float(baseline["near_zero_weighted_loss_ratio"]) > 0.83
    assert float(balanced["near_zero_weighted_loss_ratio"]) < 0.53
    assert float(mild["near_zero_weighted_loss_ratio"]) < 0.73
    assert balanced["largest_weighted_gradient_bucket"] == "G1_abs_target_lt_0_1"
    assert mild["largest_weighted_gradient_bucket"] == "G1_abs_target_lt_0_1"
    assert float(balanced["large_value_weighted_gradient_ratio"]) < 0.10
    assert float(mild["large_value_weighted_gradient_ratio"]) < 0.05
    assert float(balanced["full_weighted_ce_gradient_norm_ratio_to_baseline"]) < 1.0
    assert float(mild["full_weighted_ce_gradient_norm_ratio_to_baseline"]) < 1.0


def test_bucket_weights_are_capped_and_mean_normalized() -> None:
    for condition in ("A_baseline", "B_bucket_balanced", "C_mild"):
        row = _row("weighting_condition_audit.csv", condition=condition)
        assert abs(float(row["mean_normalized_sample_weight"]) - 1.0) < 1e-6
    g1 = _row("bucket_weight_audit.csv", condition="B_bucket_balanced", group="G1_abs_target_lt_0_1")
    g3 = _row("bucket_weight_audit.csv", condition="B_bucket_balanced", group="G3_abs_target_1_to_5")
    g4 = _row("bucket_weight_audit.csv", condition="B_bucket_balanced", group="G4_abs_target_ge_5")
    assert int(g1["sample_count"]) == 216
    assert float(g1["normalized_weight"]) < 1.0
    assert float(g3["normalized_weight"]) <= 3.0
    assert float(g4["normalized_weight"]) <= 3.0


def test_weighting_does_not_improve_raw_mae_or_ce_raw_alignment() -> None:
    diagnosis = _json("bucket_weighting_diagnosis.json")
    assert diagnosis["bucket_weighting_reduces_near_zero_loss_dominance"]["B_bucket_balanced"] is True
    assert diagnosis["bucket_weighting_reduces_near_zero_loss_dominance"]["C_mild"] is True
    assert diagnosis["large_value_new_gradient_dominance"]["B_bucket_balanced"] is False
    assert diagnosis["large_value_new_gradient_dominance"]["C_mild"] is False
    assert diagnosis["ce_raw_cosine_improves_vs_baseline_at_update0"]["B_bucket_balanced"] is False
    assert diagnosis["ce_raw_cosine_improves_vs_baseline_at_update0"]["C_mild"] is False
    assert diagnosis["near_zero_validation_raw_mae_improves_vs_baseline_update10"]["B_bucket_balanced"] is False
    assert diagnosis["positive_validation_raw_mae_improves_vs_baseline_update10"]["C_mild"] is False
    assert diagnosis["supports_sample_weighting_as_next_candidate"] is False
    assert diagnosis["do_not_continue_longer_training"] is True


def test_no_world_model_actor_slow_value_normalization_or_validation_gradients() -> None:
    hard = _json("hard_error_summary.json")["hard_error_counts"]
    assert hard["world_model_parameter_update_count"] == 0
    assert hard["actor_parameter_update_count"] == 0
    assert hard["slow_value_update_count"] == 0
    assert hard["normalization_update_count"] == 0
    assert hard["seed42_gradient_access_count"] == 0
    assert hard["seed100_access_count"] == 0
    assert hard["cpu_fallback_count"] == 0
    assert all(value == 0 for value in hard.values())
