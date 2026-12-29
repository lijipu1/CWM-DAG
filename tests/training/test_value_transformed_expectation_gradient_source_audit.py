from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/value_transformed_expectation_gradient_source_audit")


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


def test_gradient_source_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_from_100_audit.json",
        "dataset_usage_audit.json",
        "transformed_aux_gradient_source_summary.json",
        "transformed_aux_gradient_source_diagnosis.json",
        "sample_gradient_source.csv",
        "group_gradient_source.csv",
        "bin_gradient_source.csv",
        "one_step_probe.csv",
        "hard_error_summary.json",
    ):
        assert (RUN_DIR / name).exists(), name


def test_gradient_source_is_static_no_training_audit() -> None:
    manifest = _json("run_manifest.json")
    effective = yaml.safe_load((RUN_DIR / "effective_config.yaml").read_text(encoding="utf-8"))
    stage = effective["stages"]["value_transformed_expectation_gradient_source_audit"]
    assert manifest["resumed_global_step"] == 100
    assert manifest["optimizer_updates"] == 0
    assert manifest["one_step_probe_is_diagnostic_only"] is True
    assert manifest["ready_for_training"] is False
    assert stage["optimizer_updates"] == 0
    assert stage["one_step_probe_is_diagnostic_only"] is True
    assert stage["raw_value_auxiliary_used"] is False
    assert stage["uses_decoded_raw_value_in_auxiliary"] is False
    assert stage["world_model_trainable"] is False
    assert stage["tactical_actor_trainable"] is False
    assert stage["motion_actor_trainable"] is False
    assert stage["slow_value_trainable"] is False
    assert stage["normalization_state_trainable"] is False


def test_gradient_source_identifies_wide_bin_expectation_derivative() -> None:
    summary = _json("transformed_aux_gradient_source_summary.json")
    diagnosis = _json("transformed_aux_gradient_source_diagnosis.json")
    assert diagnosis["primary_source"] == "transformed expectation auxiliary differentiates through very wide raw-space two-hot bins"
    assert summary["bin_abs_max"] > 4.0e8
    assert summary["train_abs_dE_dlogit_q99"] > 1.0e6
    assert summary["train_abs_aux_logit_grad_q99"] > 1.0e5
    assert summary["transformed_aux_gradient_norm"] > 1.0e6
    assert summary["ce_gradient_norm"] < 10.0


def test_auxiliary_one_step_probe_reproduces_large_negative_shift() -> None:
    ce = _row("one_step_probe.csv", probe="ce_only", split="validation_seed42")
    aux = _row("one_step_probe.csv", probe="aux_only", split="validation_seed42")
    combined = _row("one_step_probe.csv", probe="combined", split="validation_seed42")
    assert abs(float(ce["raw_prediction_mean_shift"])) < 0.01
    assert float(aux["raw_prediction_mean_shift"]) < -10000.0
    assert float(combined["raw_prediction_mean_shift"]) < -10000.0
    assert float(combined["raw_mae_delta"]) > 10000.0


def test_group_source_records_dominant_groups() -> None:
    diagnosis = _json("transformed_aux_gradient_source_diagnosis.json")
    assert diagnosis["strongest_parameter_gradient_group"] == "G3_abs_target_1_to_5"
    assert diagnosis["strongest_logit_gradient_group"] == "target_negative"
    target_negative = _row("group_gradient_source.csv", split="train", group="target_negative")
    assert float(target_negative["max_abs_aux_logit_grad"]) > 1.0e6
    assert float(target_negative["transformed_aux_gradient_norm"]) > 1.0e6


def test_gradient_source_hard_errors_zero() -> None:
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
