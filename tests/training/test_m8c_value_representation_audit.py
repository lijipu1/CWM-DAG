from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/m8c_value_representation_audit")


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


def test_value_representation_audit_outputs_exist() -> None:
    for name in (
        "m8c_value_representation_audit.md",
        "value_representation_summary.json",
        "support_comparison.csv",
        "tail_mass_risk_by_support.csv",
        "raw_expectation_sensitivity.csv",
        "ce_raw_mae_consistency.csv",
        "run_manifest.json",
        "hard_error_summary.json",
    ):
        assert (RUN_DIR / name).exists(), name


def test_audit_does_not_train_or_access_seed100_or_sumo() -> None:
    manifest = _json("run_manifest.json")
    hard = _json("hard_error_summary.json")["hard_error_counts"]
    assert manifest["training_update_count"] == 0
    assert manifest["optimizer_update_count"] == 0
    assert manifest["seed100_accessed"] is False
    assert manifest["sumo_accessed"] is False
    assert hard["world_model_parameter_update_count"] == 0
    assert hard["actor_parameter_update_count"] == 0
    assert hard["value_stack_parameter_update_count"] == 0
    assert hard["seed100_access_count"] == 0
    assert hard["sumo_access_count"] == 0


def test_vehicle_specific_support_is_ranked_best() -> None:
    summary = _json("value_representation_summary.json")
    assert summary["best_support"] == "B_vehicle_train_absmax_margin_z"
    assert summary["best_fixed_z_range_support"] == "C_z5"
    assert summary["official_support"] == "A_official_z20"
    assert summary["official_is_suitable"] is False
    assert summary["ranked_supports"][0]["support"] == "B_vehicle_train_absmax_margin_z"


def test_vehicle_support_covers_targets_without_clipping_and_more_bins() -> None:
    vehicle = _row("support_comparison.csv", support="B_vehicle_train_absmax_margin_z", split="train")
    official = _row("support_comparison.csv", support="A_official_z20", split="train")
    assert float(vehicle["target_clipped_ratio"]) == 0.0
    assert float(vehicle["decode_reconstruction_max_error"]) < 1e-6
    assert int(vehicle["occupied_bin_count"]) > int(official["occupied_bin_count"]) * 4
    assert float(vehicle["raw_support_max"]) < 30.0
    assert float(official["raw_support_max"]) > 1e8


def test_vehicle_support_reduces_tail_contribution_and_sensitivity() -> None:
    vehicle_tail = _row("tail_mass_risk_by_support.csv", support="B_vehicle_train_absmax_margin_z", split="train", outer_bin_width_each_side="16")
    official_tail = _row("tail_mass_risk_by_support.csv", support="A_official_z20", split="train", outer_bin_width_each_side="16")
    vehicle_sens = _row("raw_expectation_sensitivity.csv", support="B_vehicle_train_absmax_margin_z", split="train")
    official_sens = _row("raw_expectation_sensitivity.csv", support="A_official_z20", split="train")
    assert float(vehicle_tail["prediction_outer_abs_raw_contribution_mean"]) < 10.0
    assert float(official_tail["prediction_outer_abs_raw_contribution_mean"]) > 1e7
    assert float(vehicle_sens["abs_d_raw_expectation_d_logit_p99"]) < 1.0
    assert float(official_sens["abs_d_raw_expectation_d_logit_p99"]) > 1e6


def test_fixed_z5_is_best_fixed_range_and_official_z20_matches_c_z20() -> None:
    z5 = _row("support_comparison.csv", support="C_z5", split="train")
    z10 = _row("support_comparison.csv", support="C_z10", split="train")
    official = _row("support_comparison.csv", support="A_official_z20", split="train")
    z20 = _row("support_comparison.csv", support="C_z20", split="train")
    assert float(z5["target_clipped_ratio"]) == 0.0
    assert float(z5["raw_support_max"]) < float(z10["raw_support_max"])
    assert float(official["raw_support_max"]) == float(z20["raw_support_max"])
    assert int(z5["occupied_bin_count"]) > int(z10["occupied_bin_count"])


def test_all_value_representation_hard_errors_zero() -> None:
    hard = _json("hard_error_summary.json")
    assert hard["all_hard_errors_zero"] is True
    assert all(value == 0 for value in hard["hard_error_counts"].values())
