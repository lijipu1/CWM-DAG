from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/value_objective_alignment_audit")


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


def test_objective_alignment_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_from_100_audit.json",
        "slowtar_fix_audit.json",
        "dataset_usage_audit.json",
        "twohot_bins_audit.json",
        "group_sample_statistics.csv",
        "group_loss_contribution.csv",
        "group_gradient_contribution.csv",
        "gradient_conflict_matrix.csv",
        "ce_vs_raw_mae_gradient_alignment.csv",
        "fixed_target_group_replay.csv",
        "raw_expectation_decode_comparison.csv",
        "objective_alignment_diagnosis.json",
        "selected_next_single_factor.json",
        "hard_error_summary.json",
        "group_raw_mae_replay.png",
        "group_target_bin_mass_replay.png",
        "gradient_conflict_cosines.png",
    ):
        assert (RUN_DIR / name).exists(), name


def test_alignment_audit_resumes_step100_and_does_not_allow_longer_training() -> None:
    manifest = _json("run_manifest.json")
    resume = _json("resume_from_100_audit.json")
    assert manifest["resumed_global_step"] == 100
    assert manifest["resumed_from_checkpoint"].endswith("value_stack_joint_smoke_100/final_checkpoint")
    assert resume["ready_to_resume_from_step_100"] is True
    assert manifest["fixed_target_updates"] == 10
    assert manifest["snapshot_updates"] == [0, 1, 2, 5, 10]
    assert manifest["ready_for_longer_training"] is False
    assert manifest["seed100_accessed"] is False


def test_alignment_audit_uses_slowtar_false_only() -> None:
    audit = _json("slowtar_fix_audit.json")
    assert audit["original_slowtar"] is True
    assert audit["effective_slowtar"] is False
    assert audit["all_other_tracked_parameters_unchanged"] is True
    effective = yaml.safe_load((RUN_DIR / "effective_config.yaml").read_text(encoding="utf-8"))
    stage = effective["stages"]["value_objective_alignment_audit"]
    assert stage["value_stack"]["slowtar"] is False
    assert stage["single_factor_condition"] == "value_stack.slowtar=false"


def test_near_zero_samples_are_the_majority() -> None:
    diagnosis = _json("objective_alignment_diagnosis.json")
    row = _row("group_sample_statistics.csv", split="train", group="G1_abs_target_lt_0_1")
    assert diagnosis["largest_sample_count_group"] == "G1_abs_target_lt_0_1"
    assert int(row["sample_count"]) == 216
    assert float(row["sample_ratio"]) > 0.84


def test_mean_ce_and_total_ce_groups_are_distinct() -> None:
    diagnosis = _json("objective_alignment_diagnosis.json")
    g3 = _row("group_loss_contribution.csv", split="train", group="G3_abs_target_1_to_5")
    g1 = _row("group_loss_contribution.csv", split="train", group="G1_abs_target_lt_0_1")
    assert diagnosis["largest_mean_ce_group"] == "G3_abs_target_1_to_5"
    assert diagnosis["largest_total_ce_group"] == "G1_abs_target_lt_0_1"
    assert float(g3["mean_ce"]) > float(g1["mean_ce"])
    assert float(g1["total_ce_ratio"]) > 0.83


def test_near_zero_gradient_dominates_weighted_contribution() -> None:
    diagnosis = _json("objective_alignment_diagnosis.json")
    g1 = _row("group_gradient_contribution.csv", split="train", group="G1_abs_target_lt_0_1")
    g4 = _row("group_gradient_contribution.csv", split="train", group="G4_abs_target_ge_5")
    assert diagnosis["largest_weighted_gradient_group"] == "G1_abs_target_lt_0_1"
    assert diagnosis["large_value_gradient_exceeds_near_zero"] is False
    assert float(g1["weighted_ce_gradient_contribution_ratio"]) > 0.30
    assert float(g1["weighted_ce_gradient_norm"]) > float(g4["weighted_ce_gradient_norm"])


def test_gradient_conflicts_are_recorded() -> None:
    diagnosis = _json("objective_alignment_diagnosis.json")
    g1_g4 = _row("gradient_conflict_matrix.csv", left_group="G1_abs_target_lt_0_1", right_group="G4_abs_target_ge_5")
    pos_neg = _row("gradient_conflict_matrix.csv", left_group="target_negative", right_group="target_positive")
    assert diagnosis["near_zero_vs_large_gradient_conflict"] is True
    assert float(g1_g4["ce_gradient_cosine"]) < 0.0
    assert g1_g4["gradient_conflict"] == "True"
    assert diagnosis["positive_vs_negative_gradient_conflict"] is False
    assert float(pos_neg["ce_gradient_cosine"]) > 0.9


def test_ce_and_raw_mae_gradients_are_misaligned() -> None:
    diagnosis = _json("objective_alignment_diagnosis.json")
    all_row = _row("ce_vs_raw_mae_gradient_alignment.csv", split="train", group="all_samples")
    assert abs(float(all_row["ce_vs_raw_mae_gradient_cosine"])) < 1e-5
    assert all_row["objective_metric_misalignment"] == "True"
    assert abs(float(diagnosis["full_ce_vs_raw_mae_gradient_cosine"])) < 1e-5


def test_ten_update_replay_shows_near_zero_and_positive_worsen() -> None:
    diagnosis = _json("objective_alignment_diagnosis.json")
    near_zero = _row("fixed_target_group_replay.csv", split="validation_seed42", group="G1_abs_target_lt_0_1", update="10")
    positive = _row("fixed_target_group_replay.csv", split="validation_seed42", group="target_positive", update="10")
    large = _row("fixed_target_group_replay.csv", split="validation_seed42", group="G4_abs_target_ge_5", update="10")
    assert "G1_abs_target_lt_0_1" in diagnosis["groups_worsened_after_10_updates"]
    assert "target_positive" in diagnosis["groups_worsened_after_10_updates"]
    assert "G4_abs_target_ge_5" in diagnosis["groups_improved_after_10_updates"]
    assert float(near_zero["raw_mae_delta_from_update0"]) > 0.0
    assert float(positive["raw_mae_delta_from_update0"]) > 0.0
    assert float(large["raw_mae_delta_from_update0"]) < 0.0


def test_selected_next_single_factor_is_diagnostic_only() -> None:
    selected = _json("selected_next_single_factor.json")
    assert "sample weighting" in selected["selected_candidate"]
    assert selected["ready_to_run_candidate"] is False
    assert "learning_rate" in selected["forbidden_changes"]
    assert "reward" in selected["forbidden_changes"]


def test_no_world_model_actor_slow_value_or_normalization_updates() -> None:
    hard = _json("hard_error_summary.json")["hard_error_counts"]
    assert hard["world_model_parameter_update_count"] == 0
    assert hard["actor_parameter_update_count"] == 0
    assert hard["slow_value_update_count"] == 0
    assert hard["normalization_update_count"] == 0
    assert hard["seed42_gradient_access_count"] == 0
    assert hard["seed100_access_count"] == 0


def test_all_alignment_hard_errors_zero() -> None:
    summary = _json("hard_error_summary.json")
    assert summary["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())
