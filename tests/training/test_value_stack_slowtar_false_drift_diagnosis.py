from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/value_stack_slowtar_false_drift_diagnosis")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_slowtar_false_drift_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "slowtar_fix_audit.json",
        "joint_training_50_updates.csv",
        "seed42_validation_history.csv",
        "reward_component_history.csv",
        "bootstrap_component_history.csv",
        "lambda_return_decomposition.csv",
        "online_value_history.csv",
        "value_target_history.csv",
        "fixed_target_fit.csv",
        "drift_timeline.json",
        "remaining_drift_diagnosis.json",
        "checkpoint_restore_audit.json",
        "hard_error_summary.json",
        "validation_raw_mae_vs_step.png",
        "bootstrap_ratio_vs_step.png",
        "raw_prediction_mean_vs_step.png",
        "raw_target_mean_vs_step.png",
    ):
        assert (RUN_DIR / name).exists(), name


def test_drift_diagnosis_resumes_step100_and_runs_only_50_updates() -> None:
    manifest = _json(RUN_DIR / "run_manifest.json")
    assert manifest["resumed_global_step"] == 100
    assert manifest["resumed_from_checkpoint"].endswith("value_stack_joint_smoke_100/final_checkpoint")
    assert manifest["actual_final_global_step"] == 150
    assert manifest["additional_updates_completed"] == 50
    assert manifest["ready_for_longer_training"] is False
    assert manifest["seed100_accessed"] is False


def test_slowtar_false_is_the_only_config_change() -> None:
    audit = _json(RUN_DIR / "slowtar_fix_audit.json")
    assert audit["original_slowtar"] is True
    assert audit["effective_slowtar"] is False
    assert audit["all_other_tracked_parameters_unchanged"] is True
    effective = yaml.safe_load((RUN_DIR / "effective_config.yaml").read_text(encoding="utf-8"))
    stage = effective["stages"]["value_stack_slowtar_false_drift_diagnosis"]
    assert stage["value_stack"]["slowtar"] is False
    assert stage["fixed_target_updates"] == 10


def test_every_five_updates_recorded() -> None:
    rows = _rows(RUN_DIR / "seed42_validation_history.csv")
    assert [int(row["step"]) for row in rows] == list(range(100, 151, 5))


def test_residual_drift_timeline_recorded() -> None:
    timeline = _json(RUN_DIR / "drift_timeline.json")
    assert timeline["raw_prediction_drift_first_step"] == 105
    assert timeline["bootstrap_contribution_increase_first_step"] == 105
    assert timeline["lambda_return_target_drift_first_step"] == 125
    assert timeline["validation_mae_first_increase_step"] == 105
    assert timeline["reward_component_drift_first_step"] is None
    assert timeline["ordered_events_relative_10pct"]
    assert timeline["ordered_events_first_change"]


def test_reward_stable_but_bootstrap_grows() -> None:
    reward = [row for row in _rows(RUN_DIR / "reward_component_history.csv") if row["split"] == "validation_seed42"]
    bootstrap = [row for row in _rows(RUN_DIR / "bootstrap_component_history.csv") if row["split"] == "validation_seed42"]
    assert float(reward[-1]["reward_contribution_ratio_relative_drift"]) < 0.10
    assert float(bootstrap[-1]["bootstrap_contribution_ratio"]) > float(bootstrap[0]["bootstrap_contribution_ratio"])
    assert float(bootstrap[-1]["bootstrap_contribution_ratio_relative_drift"]) > 1.0


def test_fixed_target_diagnostic_does_not_improve_raw_mae() -> None:
    rows = _rows(RUN_DIR / "fixed_target_fit.csv")
    assert [int(row["update"]) for row in rows] == list(range(0, 11))
    assert float(rows[-1]["transformed_loss"]) < float(rows[0]["transformed_loss"])
    assert float(rows[-1]["raw_mae"]) > float(rows[0]["raw_mae"])
    assert all(row["actor_updated"] == "False" for row in rows)
    assert all(row["slow_value_updated"] == "False" for row in rows)
    assert all(row["normalization_updated"] == "False" for row in rows)


def test_diagnosis_classifies_remaining_root() -> None:
    manifest = _json(RUN_DIR / "run_manifest.json")
    diagnosis = _json(RUN_DIR / "remaining_drift_diagnosis.json")
    assert diagnosis["slowtar_false_has_residual_bootstrap_drift"] is True
    assert diagnosis["online_value_first_mover"] is True
    assert diagnosis["reward_component_stable"] is True
    assert diagnosis["fixed_target_value_can_learn"] is False
    assert diagnosis["most_likely_remaining_root"] == "Online Value Objective / Online Value optimization"
    assert manifest["remaining_drift_diagnosis"]["recommended_next_single_factor"] == "audit two-hot value objective itself"


def test_world_model_and_safety_boundaries_hold() -> None:
    manifest = _json(RUN_DIR / "run_manifest.json")
    assert manifest["world_model_update_count"] == 0
    assert float(manifest["world_model_parameter_update_norm"]) == 0.0
    assert manifest["seed42_gradient_access_count"] == 0
    assert manifest["seed100_accessed"] is False
    restore = _json(RUN_DIR / "checkpoint_restore_audit.json")
    assert restore["all_checkpoint_restores_ok"] is True


def test_all_slowtar_false_drift_hard_errors_zero() -> None:
    summary = _json(RUN_DIR / "hard_error_summary.json")
    assert summary["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())
