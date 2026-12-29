from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/value_stack_joint_smoke_100")
STAGE_A_DIR = Path("outputs/vehicle_dreamer/value_stack_stage_a_rerun")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_joint_smoke_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "initialization_audit.json",
        "joint_training_100_updates.csv",
        "seed42_validation_history.csv",
        "raw_value_statistics.csv",
        "transformed_value_statistics.csv",
        "value_bin_support_audit.csv",
        "normalization_state_history.csv",
        "slow_value_history.csv",
        "tactical_action_history.csv",
        "motion_action_history.csv",
        "lambda_return_bootstrap_history.csv",
        "checkpoint_manifest.json",
        "checkpoint_restore_audit.json",
        "hard_error_summary.json",
        "raw_validation_mae.png",
        "transformed_validation_loss.png",
        "action_distribution.png",
        "actor_entropy.png",
        "normalization_scale.png",
        "online_slow_value_distance.png",
    ):
        assert (RUN_DIR / name).exists(), name


def test_joint_smoke_does_not_overwrite_stage_a() -> None:
    manifest = _json("run_manifest.json")
    old = json.loads((STAGE_A_DIR / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_value_stack_stage_a_rerun_not_overwritten"] is True
    assert old["stage"] == "M8C-3.1_stage_a_value_only_rerun_after_outscale_fix"
    assert old["ready_for_100_update_joint_smoke"] is True


def test_joint_smoke_fresh_initialization_and_100_update_cap() -> None:
    init = _json("initialization_audit.json")
    manifest = _json("run_manifest.json")
    rows = _rows("joint_training_100_updates.csv")
    assert init["fresh_initialization"] is True
    assert init["loaded_stage_a_checkpoint"] is False
    assert init["value_head_outscale"] == 0.0
    assert init["outscale_zero_effective"] is True
    assert manifest["joint_updates_requested"] == 100
    assert manifest["actual_updates_completed"] <= 100
    assert sorted({int(row["step"]) for row in rows}) == [0, 1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def test_world_model_frozen_and_seed_boundaries() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["backend"] == "gpu"
    assert manifest["world_model_update_count"] == 0
    assert manifest["world_model_parameter_update_norm"] == 0.0
    assert manifest["seed42_gradient_access_count"] == 0
    assert manifest["seed100_accessed"] is False


def test_joint_value_metrics_are_stable_and_not_huge() -> None:
    manifest = _json("run_manifest.json")
    val = [row for row in _rows("joint_training_100_updates.csv") if row["split"] == "validation_seed42"]
    assert max(float(row["raw_mae"]) for row in val) < 100000.0
    assert float(manifest["final_validation_raw_mae"]) <= float(manifest["initial_validation_raw_mae"]) * 1.10
    assert float(manifest["final_validation_transformed_value_loss"]) <= float(manifest["initial_validation_transformed_value_loss"]) * 1.02


def test_value_bins_and_normalization_valid() -> None:
    bins = _rows("value_bin_support_audit.csv")
    norms = _rows("normalization_state_history.csv")
    assert all(row["edge_saturation_detected"] == "False" for row in bins)
    assert all(row["invalid_value_distribution"] == "False" for row in bins)
    assert max(abs(float(row["probability_sum_error"])) for row in bins) < 1e-5
    assert all(row["validation_updated_normalization"] == "False" for row in norms if row["split"] == "validation_seed42")
    assert all(float(row["return_norm_scale"]) > 0.0 for row in norms)


def test_actor_distributions_not_collapsed() -> None:
    manifest = _json("run_manifest.json")
    motion = manifest["final_motion_probabilities"]
    assert max(float(manifest["final_tactical_wait_probability"]), float(manifest["final_tactical_enter_probability"])) <= 0.98
    assert max(float(value) for value in motion.values()) <= 0.95
    assert float(manifest["final_tactical_entropy"]) > 1e-4
    assert float(manifest["final_motion_entropy"]) > 1e-4


def test_wait_and_safety_denied_motion_gradients_zero() -> None:
    rows = _rows("motion_action_history.csv")
    assert all(abs(float(row["wait_motion_gradient_norm"])) <= 1e-12 for row in rows)
    assert all(abs(float(row["safety_denied_motion_gradient_norm"])) <= 1e-12 for row in rows)
    assert all(abs(float(row["illegal_motion_probability"])) <= 1e-6 for row in rows)


def test_lambda_bootstrap_history_recorded() -> None:
    rows = _rows("lambda_return_bootstrap_history.csv")
    assert rows
    assert {row["split"] for row in rows} == {"train", "validation_seed42"}
    assert all(row["bootstrap_contribution_ratio"] != "" for row in rows)
    assert all(row["continuation_probability_mean"] != "" for row in rows)


def test_checkpoint_restores_full_value_stack() -> None:
    restore = _json("checkpoint_restore_audit.json")
    manifest = _json("checkpoint_manifest.json")
    assert restore["checkpoint_roundtrip_executed"] is True
    assert restore["restored_global_step"] == 50
    assert restore["value_stack_params_restored"] is True
    assert restore["normalization_state_restored"] is True
    assert manifest["resume_checkpoint"]["contains_tactical_actor"] is True
    assert manifest["resume_checkpoint"]["contains_motion_actor"] is True
    assert manifest["resume_checkpoint"]["contains_value_stack"] is True


def test_joint_smoke_hard_errors_zero() -> None:
    summary = _json("hard_error_summary.json")
    manifest = _json("run_manifest.json")
    assert summary["all_hard_errors_zero"] is True
    assert manifest["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())
