from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/m8c_overall_decision_audit")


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


def test_overall_decision_outputs_exist() -> None:
    for name in (
        "overall_decision_report_zh.md",
        "overall_decision_summary.json",
        "module_status.csv",
        "root_cause_matrix.csv",
        "value_target_distribution.csv",
        "support_coverage.csv",
        "tail_mass_risk.csv",
        "m8_entry_gate.md",
        "run_manifest.json",
        "hard_error_summary.json",
    ):
        assert (RUN_DIR / name).exists(), name


def test_decision_audit_does_not_train_or_access_seed100() -> None:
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


def test_module_status_marks_value_learning_blocked_but_world_model_passed() -> None:
    world = _row("module_status.csv", module="World Model")
    value_objective = _row("module_status.csv", module="Value objective")
    online_value = _row("module_status.csv", module="Online Value")
    assert world["status"] == "PASS"
    assert world["blocking_for_m8"] == "no"
    assert value_objective["status"] == "BLOCKED"
    assert value_objective["blocking_for_m8"] == "yes"
    assert online_value["status"] == "BLOCKED"


def test_root_cause_ranking_prefers_value_support_mismatch() -> None:
    summary = _json("overall_decision_summary.json")
    assert summary["ranked_root_candidates"][0]["candidate"] == "Value representation/support mismatch"
    assert summary["ranked_root_candidates"][1]["candidate"] == "Tail probability movement lacks constraint"
    assert summary["ranked_root_candidates"][2]["candidate"] == "Adam adaptive update geometry"
    assert summary["unique_next_experiment"] == "A. Vehicle-specific value support adaptation audit"
    assert summary["m8_entry_gate_status"] == "not_ready"


def test_target_support_is_orders_of_magnitude_wider_than_vehicle_targets() -> None:
    train = _row("support_coverage.csv", split="train", metric="all_target_occupied_bins")
    assert int(train["bin_count"]) <= 30
    assert float(train["target_to_support_abs_ratio"]) < 1e-7
    assert float(train["official_max_abs_support"]) > 1e8
    assert float(train["max_abs_target"]) < 25.0


def test_tail_bins_unused_by_target_but_have_prediction_mass() -> None:
    train = _row("tail_mass_risk.csv", split="train", outer_bin_width_each_side="16")
    val = _row("tail_mass_risk.csv", split="validation_seed42", outer_bin_width_each_side="16")
    assert float(train["target_outer_probability_mass_mean"]) == 0.0
    assert float(val["target_outer_probability_mass_mean"]) == 0.0
    assert float(train["prediction_outer_probability_mass_mean"]) > 0.1
    assert float(val["prediction_outer_probability_mass_mean"]) > 0.1
    assert float(train["prediction_outer_abs_raw_contribution_mean"]) > 1e7


def test_all_overall_decision_hard_errors_zero() -> None:
    hard = _json("hard_error_summary.json")
    assert hard["all_hard_errors_zero"] is True
    assert all(value == 0 for value in hard["hard_error_counts"].values())
