from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/value_metric_aligned_objective_smoke")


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


def test_metric_aligned_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_from_100_audit.json",
        "dataset_usage_audit.json",
        "raw_auxiliary_scale_audit.json",
        "slowtar_fix_audit.json",
        "twohot_bins_audit.json",
        "candidate_training_history.csv",
        "candidate_group_metrics.csv",
        "candidate_bin_movement.csv",
        "candidate_outcome_comparison.csv",
        "candidate_sample_movement.csv",
        "candidate_gradient_alignment.csv",
        "ten_update_gate.json",
        "metric_aligned_candidate_diagnosis.json",
        "hard_error_summary.json",
    ):
        assert (RUN_DIR / name).exists(), name


def test_metric_aligned_resumes_step100_and_does_not_continue_after_failed_gate() -> None:
    manifest = _json("run_manifest.json")
    gate = _json("ten_update_gate.json")
    assert manifest["resumed_global_step"] == 100
    assert manifest["resumed_from_checkpoint"].endswith("value_stack_joint_smoke_100/final_checkpoint")
    assert manifest["candidate_alpha"] == 1e-7
    assert manifest["ran_to_50_updates"] is False
    assert gate["allow_continue_to_50"] is False
    updates = sorted({int(row["update"]) for row in _rows("candidate_training_history.csv")})
    assert updates == [0, 1, 2, 5, 10]


def test_metric_aligned_keeps_single_factor_boundaries() -> None:
    scale = _json("raw_auxiliary_scale_audit.json")
    effective = yaml.safe_load((RUN_DIR / "effective_config.yaml").read_text(encoding="utf-8"))
    stage = effective["stages"]["value_metric_aligned_objective_smoke"]
    assert stage["value_stack"]["slowtar"] is False
    assert stage["single_factor_condition"] == "add alpha * normalized raw Huber auxiliary to two-hot CE"
    assert stage["world_model_trainable"] is False
    assert stage["tactical_actor_trainable"] is False
    assert stage["motion_actor_trainable"] is False
    assert stage["slow_value_trainable"] is False
    assert stage["normalization_state_trainable"] is False
    assert "bucket_weighting" in stage["forbidden_changes"]
    assert scale["validation_used_for_scale"] is False
    assert scale["scale_frozen_for_all_updates"] is True


def test_candidate_fails_raw_mae_gate_despite_ce_decrease() -> None:
    diagnosis = _json("metric_aligned_candidate_diagnosis.json")
    gate = _json("ten_update_gate.json")
    assert diagnosis["continued_to_50_updates"] is False
    assert diagnosis["candidate_raw_validation_mae_better_than_baseline"] is False
    assert diagnosis["candidate_transformed_ce_delta"] < 0
    assert diagnosis["candidate_validation_raw_mae_delta"] > diagnosis["baseline_validation_raw_mae_delta"]
    assert gate["candidate_better_than_baseline_raw_mae_drift"] is False
    assert gate["candidate_not_obviously_worse_than_update0"] is False


def test_candidate_prediction_shift_explodes_in_raw_space() -> None:
    baseline = _row("candidate_training_history.csv", condition="A_baseline", update="10", split="validation_seed42")
    candidate = _row("candidate_training_history.csv", condition="B_metric_aligned", update="10", split="validation_seed42")
    assert abs(float(baseline["raw_prediction_mean_shift"])) < 0.02
    assert float(candidate["raw_prediction_mean_shift"]) > 1000.0
    assert float(candidate["raw_mae"]) > 1000.0


def test_candidate_does_not_reduce_ce_improved_raw_worsened_ratio() -> None:
    diagnosis = _json("metric_aligned_candidate_diagnosis.json")
    assert diagnosis["baseline_ce_improved_raw_worsened_ratio"] == 0.80078125
    assert diagnosis["candidate_ce_improved_raw_worsened_ratio"] > diagnosis["baseline_ce_improved_raw_worsened_ratio"]
    assert diagnosis["ce_improved_raw_worsened_ratio_reduced"] is False


def test_gradient_alignment_improves_but_aux_candidate_is_not_safe() -> None:
    diagnosis = _json("metric_aligned_candidate_diagnosis.json")
    assert diagnosis["gradient_alignment_improved"] is True
    assert diagnosis["candidate_objective_vs_raw_mae_cosine"] > diagnosis["baseline_objective_vs_raw_mae_cosine"]
    assert diagnosis["candidate_satisfies_short_stability_conditions"] is False


def test_metric_aligned_hard_errors_zero() -> None:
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
