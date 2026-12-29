from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/value_stack_slowtar_false_smoke_150")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_slowtar_false_smoke_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_from_100_audit.json",
        "slowtar_fix_audit.json",
        "joint_training_50_updates.csv",
        "seed42_validation_history.csv",
        "actor_probability_history.csv",
        "value_stack_diagnostics.csv",
        "lambda_return_bootstrap_history.csv",
        "checkpoint_restore_audit.json",
        "hard_error_summary.json",
        "validation_raw_mae.png",
        "transformed_validation_loss.png",
        "action_distribution.png",
    ):
        assert (RUN_DIR / name).exists(), name


def test_slowtar_false_smoke_resumes_from_step100_and_stops_at_150() -> None:
    manifest = _json(RUN_DIR / "run_manifest.json")
    assert manifest["resumed_global_step"] == 100
    assert manifest["resumed_from_checkpoint"].endswith("value_stack_joint_smoke_100/final_checkpoint")
    assert manifest["actual_final_global_step"] == 150
    assert manifest["additional_updates_completed"] == 50
    assert manifest["ready_for_longer_training"] is False
    assert manifest["seed100_accessed"] is False


def test_only_slowtar_changed_in_effective_config() -> None:
    audit = _json(RUN_DIR / "slowtar_fix_audit.json")
    assert audit["single_factor_fix"] == "value_stack.slowtar"
    assert audit["original_slowtar"] is True
    assert audit["effective_slowtar"] is False
    assert audit["changed_keys"] == [
        "stages.value_stack_smoke.value_stack.slowtar",
        "stages.actor_critic_single_batch.value_stack.slowtar",
    ]
    assert audit["all_other_tracked_parameters_unchanged"] is True
    effective = yaml.safe_load((RUN_DIR / "effective_config.yaml").read_text(encoding="utf-8"))
    assert effective["stages"]["value_stack_slowtar_false_smoke_150"]["value_stack"]["slowtar"] is False


def test_record_steps_are_25_to_50_update_smoke_only() -> None:
    rows = _rows(RUN_DIR / "seed42_validation_history.csv")
    assert [int(row["step"]) for row in rows] == [100, 110, 120, 130, 140, 150]
    assert max(int(row["step"]) for row in rows) <= 150


def test_world_model_frozen_and_actor_value_paths_update() -> None:
    manifest = _json(RUN_DIR / "run_manifest.json")
    assert manifest["world_model_update_count"] == 0
    assert float(manifest["world_model_parameter_update_norm"]) == 0.0
    assert float(manifest["tactical_actor_parameter_update_norm"]) > 0.0
    assert float(manifest["motion_actor_parameter_update_norm"]) > 0.0
    assert float(manifest["value_head_parameter_update_norm"]) > 0.0


def test_validation_does_not_update_normalization_and_no_seed100() -> None:
    manifest = _json(RUN_DIR / "run_manifest.json")
    hard = _json(RUN_DIR / "hard_error_summary.json")["hard_error_counts"]
    assert manifest["seed42_gradient_access_count"] == 0
    assert manifest["seed100_accessed"] is False
    assert hard["validation_normalization_update_count"] == 0
    assert hard["seed100_access_count"] == 0


def test_checkpoint_restore_and_boundaries() -> None:
    restore = _json(RUN_DIR / "checkpoint_restore_audit.json")
    assert restore["all_checkpoint_restores_ok"] is True
    assert restore["checkpoint_restore_audits"]
    hard = _json(RUN_DIR / "hard_error_summary.json")["hard_error_counts"]
    assert hard["illegal_action_count"] == 0
    assert hard["wait_motion_gradient_count"] == 0
    assert hard["safety_denied_motion_gradient_count"] == 0


def test_slowtar_false_smoke_improves_over_recorded_baseline_step150() -> None:
    manifest = _json(RUN_DIR / "run_manifest.json")
    baseline = manifest["baseline_step150_validation_raw_mae"]
    assert baseline is not None
    assert manifest["improved_vs_baseline_step150"] is True
    assert float(manifest["final_validation_raw_mae"]) < float(baseline)


def test_all_slowtar_false_smoke_hard_errors_zero() -> None:
    summary = _json(RUN_DIR / "hard_error_summary.json")
    assert summary["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())
