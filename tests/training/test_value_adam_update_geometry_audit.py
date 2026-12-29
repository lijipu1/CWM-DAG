from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/value_adam_update_geometry_audit")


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


def test_adam_update_geometry_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_from_100_audit.json",
        "dataset_usage_audit.json",
        "optimizer_state_audit.json",
        "virtual_update_geometry.csv",
        "per_layer_update_geometry.csv",
        "output_layer_tail_movement.csv",
        "alpha_scale_invariance.csv",
        "optimizer_state_comparison.csv",
        "tail_sensitivity.csv",
        "probability_movement_by_bin.csv",
        "adam_update_geometry_diagnosis.json",
        "hard_error_summary.json",
    ):
        assert (RUN_DIR / name).exists(), name


def test_checkpoint_adam_state_restored_and_previous_probes_recorded() -> None:
    audit = _json("optimizer_state_audit.json")
    checkpoint = audit["checkpoint_optimizer_state"]
    fresh = audit["fresh_optimizer_state"]
    previous = audit["previous_probe_optimizer_state_source"]
    assert checkpoint["optimizer_count"] == 100
    assert checkpoint["first_moment_restored"] is True
    assert checkpoint["second_moment_restored"] is True
    assert checkpoint["first_moment_norm"] > 0.0
    assert checkpoint["second_moment_norm"] > 0.0
    assert fresh["optimizer_count"] == 0
    assert fresh["first_moment_restored"] is False
    assert fresh["second_moment_restored"] is False
    assert previous["M8C_3_19_one_step_probe"] == "fresh_zero_state"
    assert previous["M8C_3_20_one_step_probe"] == "fresh_zero_state"
    assert previous["current_audit_uses_checkpoint_state"] is True


def test_adam_geometry_keeps_all_updates_virtual_only() -> None:
    manifest = _json("run_manifest.json")
    hard = _json("hard_error_summary.json")["hard_error_counts"]
    assert manifest["resumed_global_step"] == 100
    assert manifest["optimizer_steps_are_virtual_only"] is True
    assert manifest["production_optimizer_updates"] == 0
    assert manifest["ready_for_training"] is False
    assert hard["world_model_parameter_update_count"] == 0
    assert hard["actor_parameter_update_count"] == 0
    assert hard["value_stack_parameter_update_count"] == 0
    assert hard["slow_value_update_count"] == 0
    assert hard["normalization_update_count"] == 0
    assert hard["seed100_access_count"] == 0
    assert hard["sumo_access_count"] == 0
    assert hard["cpu_fallback_count"] == 0
    assert all(value == 0 for value in hard.values())


def test_adam_scale_invariance_detected_for_checkpoint_and_fresh_state() -> None:
    diagnosis = _json("adam_update_geometry_diagnosis.json")
    fresh_scale = _row("alpha_scale_invariance.csv", optimizer_state_source="fresh", gradient_scale="0.01")
    checkpoint_scale = _row("alpha_scale_invariance.csv", optimizer_state_source="checkpoint", gradient_scale="0.01")
    assert diagnosis["adam_scale_invariance_detected_fresh"] is True
    assert diagnosis["adam_scale_invariance_detected_checkpoint"] is True
    assert float(fresh_scale["update_norm_ratio_to_scale1"]) > 0.5
    assert float(checkpoint_scale["update_norm_ratio_to_scale1"]) > 0.99
    assert float(fresh_scale["adam_scale_invariance_effect"]) > 50.0
    assert float(checkpoint_scale["adam_scale_invariance_effect"]) > 90.0


def test_fresh_optimizer_reproduces_aux_only_raw_shift_but_checkpoint_reduces_it() -> None:
    diagnosis = _json("adam_update_geometry_diagnosis.json")
    fresh = float(diagnosis["fresh_aux_validation_raw_shift"])
    checkpoint = float(diagnosis["checkpoint_aux_validation_raw_shift"])
    fresh_combined = float(diagnosis["fresh_combined_validation_raw_shift"])
    checkpoint_combined = float(diagnosis["checkpoint_combined_validation_raw_shift"])
    assert fresh < -10000.0
    assert checkpoint < -1000.0
    assert abs(checkpoint) < abs(fresh)
    assert abs(fresh_combined) < 0.01
    assert checkpoint_combined < -100.0


def test_hidden_weight_layer_has_largest_update_over_gradient_amplification() -> None:
    diagnosis = _json("adam_update_geometry_diagnosis.json")
    layer = diagnosis["most_abnormal_layer_by_update_over_gradient"]
    assert layer["condition"] == "symlog_aux_only"
    assert layer["optimizer_state_source"] == "checkpoint"
    assert layer["layer_index"] == 0
    assert layer["parameter"] == "w"
    assert layer["is_output_layer"] is False
    assert float(layer["gradient_l2_norm"]) < 0.001
    assert float(layer["update_norm_div_gradient_norm"]) > 20.0


def test_extreme_tail_bins_dominate_aux_only_raw_shift() -> None:
    diagnosis = _json("adam_update_geometry_diagnosis.json")
    top = diagnosis["largest_tail_bin_contribution"]
    assert top["condition"] == "symlog_aux_only"
    assert top["optimizer_state_source"] == "fresh"
    assert top["bin_index"] == 254
    assert top["bin_value"] > 1.0e8
    assert top["delta_probability"] < 0.0
    assert top["raw_expectation_contribution_delta"] < -1000.0
    sensitivity = _row(
        "tail_sensitivity.csv",
        condition="symlog_aux_only",
        optimizer_state_source="fresh",
        perturbation_scale="0.001",
    )
    assert float(sensitivity["decoded_raw_prediction_mean_delta"]) < -10.0
    assert abs(float(sensitivity["high_tail_probability_delta"])) < 1.0e-6


def test_checkpoint_and_fresh_optimizer_state_produce_different_virtual_geometry() -> None:
    comparison = _row("optimizer_state_comparison.csv", condition="symlog_aux_only", split="validation_seed42")
    combined = _row("optimizer_state_comparison.csv", condition="symlog_combined", split="validation_seed42")
    assert float(comparison["checkpoint_to_fresh_update_norm_ratio"]) > 1.5
    assert float(comparison["checkpoint_to_fresh_abs_shift_ratio"]) < 0.2
    assert float(combined["checkpoint_to_fresh_abs_shift_ratio"]) > 100000.0
