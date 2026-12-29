from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/value_official_decode_semantics_audit")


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


def test_official_decode_semantics_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_from_100_audit.json",
        "dataset_usage_audit.json",
        "official_twohot_decode_semantics.json",
        "vehicle_twohot_decode_semantics.json",
        "official_vs_vehicle_decode_semantics.csv",
        "static_decode_comparison.csv",
        "sample_decode_comparison.csv",
        "tail_probability_perturbation.csv",
        "decode_gradient_comparison.csv",
        "decode_gradient_by_bin.csv",
        "decode_semantics_diagnosis.json",
        "hard_error_summary.json",
    ):
        assert (RUN_DIR / name).exists(), name


def test_official_symexp_twohot_uses_raw_bin_expectation() -> None:
    official = _json("official_twohot_decode_semantics.json")
    assert official["symlog"]["file"] == "third_party/dreamerv3/embodied/jax/nets.py"
    assert official["symexp"]["file"] == "third_party/dreamerv3/embodied/jax/nets.py"
    assert official["symexp_twohot_head"]["file"] == "third_party/dreamerv3/embodied/jax/heads.py"
    assert official["twohot_pred"]["file"] == "third_party/dreamerv3/embodied/jax/outs.py"
    assert official["twohot_pred"]["class_line"] > 250
    assert official["twohot_pred"]["pred_line"] > official["twohot_pred"]["class_line"]
    assert official["twohot_pred"]["loss_line"] > official["twohot_pred"]["pred_line"]
    assert official["support_space"] == "raw symexp support"
    assert official["expectation_space"] == "raw value space"
    assert official["symexp_after_expectation"] is False
    assert official["raw_bin_expectation"] is True


def test_vehicle_decode_matches_official_semantics_and_values() -> None:
    vehicle = _json("vehicle_twohot_decode_semantics.json")
    diagnosis = _json("decode_semantics_diagnosis.json")
    manifest = _json("run_manifest.json")
    assert vehicle["support_space"] == "raw symexp support"
    assert vehicle["raw_bin_expectation"] is True
    assert vehicle["symexp_after_expectation"] is False
    assert vehicle["vehicle_specific_decode"] is False
    assert diagnosis["official_vehicle_decode_max_abs_diff"] == 0.0
    assert diagnosis["vehicle_specific_decode_detected"] is False
    assert manifest["official_vehicle_decode_max_abs_diff"] == 0.0
    for split in ("train", "validation_seed42"):
        diff = _row("static_decode_comparison.csv", split=split, decoder="vehicle_current_vs_official_absdiff")
        assert float(diff["raw_prediction_max_abs_diff"]) == 0.0


def test_current_decode_is_not_symexp_after_transformed_expectation() -> None:
    diagnosis = _json("decode_semantics_diagnosis.json")
    assert diagnosis["official_decode_is_raw_bin_expectation"] is True
    assert diagnosis["official_decode_is_symexp_after_transformed_expectation"] is False
    assert diagnosis["current_vehicle_uses_raw_bin_expectation"] is True
    vehicle = _row("static_decode_comparison.csv", split="validation_seed42", decoder="vehicle_current")
    alternative = _row("static_decode_comparison.csv", split="validation_seed42", decoder="diagnostic_symexp_after_symlog_expectation")
    assert vehicle["expectation_space"] == "raw"
    assert alternative["expectation_space"] == "symlog"
    assert vehicle["symexp_after_expectation"] == "False"
    assert alternative["symexp_after_expectation"] == "True"


def test_tail_probability_perturbation_is_raw_bin_decode_property() -> None:
    row = _row(
        "tail_probability_perturbation.csv",
        scenario="m8c321_like_low_plus_high_minus",
        epsilon="1e-06",
    )
    assert float(row["official_a_delta_raw_mean"]) < -900.0
    assert abs(float(row["diagnostic_b_delta_raw_mean"])) < 1.0e-3
    assert float(row["abs_delta_ratio_a_over_b"]) > 1.0e7
    diagnosis = _json("decode_semantics_diagnosis.json")
    assert diagnosis["tail_sensitivity_source"] == "official symexp_twohot raw-bin expectation semantics, not a Vehicle-specific decode difference"


def test_official_and_vehicle_raw_decode_have_same_tail_sensitive_gradient() -> None:
    vehicle = _row("decode_gradient_comparison.csv", decoder="vehicle_current_raw_bin_expectation")
    official = _row("decode_gradient_comparison.csv", decoder="official_twohot_raw_bin_expectation")
    alternative = _row("decode_gradient_comparison.csv", decoder="diagnostic_symexp_after_symlog_expectation")
    assert float(vehicle["raw_prediction_gradient_p99"]) == float(official["raw_prediction_gradient_p99"])
    assert float(official["raw_prediction_gradient_p99"]) > 1.0e6
    assert float(alternative["raw_prediction_gradient_p99"]) < 0.1
    assert float(official["raw_prediction_gradient_p99"]) / float(alternative["raw_prediction_gradient_p99"]) > 1.0e7
    assert float(official["tail_bin_gradient_p99"]) > float(official["raw_prediction_gradient_p99"])


def test_extreme_bins_dominate_gradient_contribution() -> None:
    diagnosis = _json("decode_semantics_diagnosis.json")
    largest = diagnosis["largest_gradient_bin"]
    assert largest["is_tail_bin"] is True
    assert largest["bin_index"] in (0, 254)
    assert abs(float(largest["raw_bin_value"])) > 1.0e8
    assert float(largest["mean_abs_gradient"]) > 1.0e6


def test_official_decode_audit_hard_errors_zero() -> None:
    manifest = _json("run_manifest.json")
    hard = _json("hard_error_summary.json")["hard_error_counts"]
    assert manifest["resumed_global_step"] == 100
    assert manifest["training_update_count"] == 0
    assert manifest["optimizer_update_count"] == 0
    assert manifest["ready_for_training"] is False
    assert hard["world_model_parameter_update_count"] == 0
    assert hard["actor_parameter_update_count"] == 0
    assert hard["value_stack_parameter_update_count"] == 0
    assert hard["slow_value_update_count"] == 0
    assert hard["normalization_update_count"] == 0
    assert hard["optimizer_update_count"] == 0
    assert hard["official_vehicle_decode_mismatch_count"] == 0
    assert hard["seed100_access_count"] == 0
    assert hard["sumo_access_count"] == 0
    assert hard["cpu_fallback_count"] == 0
    assert all(value == 0 for value in hard.values())
