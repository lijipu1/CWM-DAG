from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/value_transformed_expectation_alignment_smoke")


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


def test_transformed_expectation_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_from_100_audit.json",
        "dataset_usage_audit.json",
        "transformed_auxiliary_preflight.json",
        "slowtar_fix_audit.json",
        "twohot_bins_audit.json",
        "candidate_training_history.csv",
        "candidate_group_metrics.csv",
        "candidate_bin_movement.csv",
        "candidate_outcome_comparison.csv",
        "candidate_sample_movement.csv",
        "candidate_gradient_alignment.csv",
        "ten_update_gate.json",
        "transformed_expectation_candidate_diagnosis.json",
        "hard_error_summary.json",
    ):
        assert (RUN_DIR / name).exists(), name


def test_transformed_expectation_resumes_step100_and_stops_at_gate() -> None:
    manifest = _json("run_manifest.json")
    gate = _json("ten_update_gate.json")
    assert manifest["resumed_global_step"] == 100
    assert manifest["resumed_from_checkpoint"].endswith("value_stack_joint_smoke_100/final_checkpoint")
    assert manifest["continued_to_50_updates"] is False
    assert manifest["ready_for_50_update_next_stage"] is False
    assert gate["allow_continue_to_50"] is False
    updates = sorted({int(row["update"]) for row in _rows("candidate_training_history.csv")})
    assert updates == [0, 1, 2, 5, 10]


def test_transformed_expectation_keeps_single_factor_boundaries() -> None:
    effective = yaml.safe_load((RUN_DIR / "effective_config.yaml").read_text(encoding="utf-8"))
    stage = effective["stages"]["value_transformed_expectation_alignment_smoke"]
    manifest = _json("run_manifest.json")
    assert stage["value_stack"]["slowtar"] is False
    assert stage["single_factor_condition"] == "add alpha * transformed expectation Huber auxiliary to two-hot CE"
    assert stage["raw_value_auxiliary_used"] is False
    assert stage["uses_decoded_raw_value_in_auxiliary"] is False
    assert stage["auxiliary_gradient_path_excludes_symexp"] is True
    assert stage["auxiliary_gradient_path_excludes_raw_recovery"] is True
    assert stage["world_model_trainable"] is False
    assert stage["tactical_actor_trainable"] is False
    assert stage["motion_actor_trainable"] is False
    assert stage["slow_value_trainable"] is False
    assert stage["normalization_state_trainable"] is False
    assert "raw_Huber_loss" in stage["forbidden_changes"]
    assert manifest["raw_value_auxiliary_used"] is False
    assert manifest["uses_decoded_raw_value_in_auxiliary"] is False


def test_preflight_alpha_is_single_small_auxiliary_choice() -> None:
    preflight = _json("transformed_auxiliary_preflight.json")
    assert preflight["alpha"] > 0.0
    assert preflight["alpha"] <= 0.05
    assert preflight["alpha_selection"]["method"].endswith("no sweep")
    assert preflight["weighted_aux_to_ce_gradient_norm_ratio"] <= preflight["dominance_stop_threshold"]
    assert preflight["auxiliary_uses_raw_value_recovery"] is False
    assert preflight["auxiliary_uses_symexp"] is False
    assert preflight["raw_mae_used_for_training"] is False


def test_candidate_fails_gate_without_raw_huber_positive_explosion() -> None:
    diagnosis = _json("transformed_expectation_candidate_diagnosis.json")
    gate = _json("ten_update_gate.json")
    assert diagnosis["candidate_worth_next_50_update_stage"] is False
    assert diagnosis["candidate_twohot_ce_delta"] < 0
    assert diagnosis["candidate_validation_raw_mae_delta"] > diagnosis["baseline_validation_raw_mae_delta"]
    assert diagnosis["raw_prediction_explosion_avoided"] is False
    assert gate["candidate_no_raw_prediction_explosion"] is False
    assert gate["candidate_better_than_baseline_raw_mae_drift"] is False
    assert gate["auxiliary_does_not_dominate_gradient"] is False


def test_candidate_prediction_shift_is_negative_not_raw_huber_positive_failure() -> None:
    baseline = _row("candidate_training_history.csv", condition="A_baseline", update="10", split="validation_seed42")
    candidate = _row("candidate_training_history.csv", condition="B_transformed_expectation", update="10", split="validation_seed42")
    assert abs(float(baseline["raw_prediction_mean_shift"])) < 0.02
    assert float(candidate["raw_prediction_mean_shift"]) < -100.0
    assert float(candidate["raw_prediction_mean_shift"]) > -1000.0


def test_candidate_does_not_reduce_ce_improved_raw_worsened_ratio() -> None:
    diagnosis = _json("transformed_expectation_candidate_diagnosis.json")
    assert diagnosis["baseline_ce_improved_raw_worsened_ratio"] == 0.80078125
    assert diagnosis["candidate_ce_improved_raw_worsened_ratio"] > diagnosis["baseline_ce_improved_raw_worsened_ratio"]
    assert diagnosis["ce_improved_raw_worsened_ratio_reduced"] is False


def test_transformed_expectation_hard_errors_zero() -> None:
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
