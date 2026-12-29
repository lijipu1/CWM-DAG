from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/value_symlog_expectation_alignment_audit")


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


def test_symlog_expectation_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_from_100_audit.json",
        "dataset_usage_audit.json",
        "support_gradient_audit.json",
        "symlog_expectation_training_history.csv",
        "symlog_expectation_group_metrics.csv",
        "symlog_expectation_outcome_comparison.csv",
        "symlog_expectation_sample_movement.csv",
        "symlog_expectation_gradient_alignment.csv",
        "one_step_probe.csv",
        "ten_update_gate.json",
        "symlog_expectation_alignment_diagnosis.json",
        "hard_error_summary.json",
    ):
        assert (RUN_DIR / name).exists(), name


def test_symlog_expectation_keeps_diagnostic_boundaries() -> None:
    manifest = _json("run_manifest.json")
    effective = yaml.safe_load((RUN_DIR / "effective_config.yaml").read_text(encoding="utf-8"))
    stage = effective["stages"]["value_symlog_expectation_alignment_audit"]
    assert manifest["resumed_global_step"] == 100
    assert manifest["production_optimizer_updates"] == 0
    assert manifest["diagnostic_probe_updates"] == 10
    assert manifest["production_value_head_replaced"] is False
    assert manifest["official_twohot_bins_changed"] is False
    assert manifest["raw_value_auxiliary_used"] is False
    assert manifest["uses_decoded_raw_value_in_auxiliary"] is False
    assert stage["world_model_trainable"] is False
    assert stage["tactical_actor_trainable"] is False
    assert stage["motion_actor_trainable"] is False
    assert stage["slow_value_trainable"] is False
    assert stage["normalization_state_trainable"] is False


def test_symlog_support_removes_static_wide_bin_gradient_amplification() -> None:
    support = _json("support_gradient_audit.json")
    assert support["raw_support_aux_gradient_norm"] > 1.0e6
    assert support["symlog_support_aux_gradient_norm"] < 1.0
    assert support["raw_to_symlog_aux_gradient_norm_ratio"] > 1.0e6
    assert support["raw_to_symlog_dE_dlogit_q99_ratio"] > 1.0e6
    assert support["symlog_support_spacing_min"] > 0.15
    assert support["symlog_support_spacing_max"] < 0.16


def test_symlog_combined_one_step_is_stable_but_aux_only_is_not() -> None:
    raw_aux = _row("one_step_probe.csv", probe="raw_support_aux_only", split="validation_seed42")
    z_aux = _row("one_step_probe.csv", probe="symlog_aux_only", split="validation_seed42")
    combined = _row("one_step_probe.csv", probe="symlog_combined", split="validation_seed42")
    assert float(raw_aux["raw_prediction_mean_shift"]) < -10000.0
    assert float(z_aux["raw_prediction_mean_shift"]) < -10000.0
    assert abs(float(combined["raw_prediction_mean_shift"])) < 0.01
    assert float(combined["raw_mae_delta"]) < 0.01


def test_symlog_candidate_fails_ten_update_gate() -> None:
    gate = _json("ten_update_gate.json")
    diagnosis = _json("symlog_expectation_alignment_diagnosis.json")
    assert gate["candidate_worth_static_followup"] is False
    assert gate["candidate_better_than_baseline_raw_mae_drift"] is False
    assert gate["candidate_no_raw_prediction_explosion"] is False
    assert gate["auxiliary_does_not_dominate_gradient"] is True
    assert diagnosis["candidate_validation_raw_mae_delta"] > diagnosis["baseline_validation_raw_mae_delta"]
    assert diagnosis["ce_improved_raw_worsened_ratio_reduced"] is False


def test_symlog_expectation_hard_errors_zero() -> None:
    hard = _json("hard_error_summary.json")["hard_error_counts"]
    assert hard["world_model_parameter_update_count"] == 0
    assert hard["actor_parameter_update_count"] == 0
    assert hard["value_stack_parameter_update_count"] == 0
    assert hard["slow_value_update_count"] == 0
    assert hard["normalization_update_count"] == 0
    assert hard["seed42_gradient_access_count"] == 0
    assert hard["seed100_access_count"] == 0
    assert hard["sumo_access_count"] == 0
    assert hard["cpu_fallback_count"] == 0
    assert all(value == 0 for value in hard.values())
