from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


RUN_DIR = Path("outputs/vehicle_dreamer/value_stack_smoke")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_value_stack_smoke_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "legacy_value_path_disable_audit.json",
        "value_only_calibration.csv",
        "value_stack_training.csv",
        "raw_transformed_value_statistics.csv",
        "value_bin_support_audit.csv",
        "normalization_state_history.csv",
        "slow_value_history.csv",
        "tactical_actor_training.csv",
        "motion_actor_training.csv",
        "seed42_validation.csv",
        "checkpoint_manifest.json",
        "checkpoint_restore_audit.json",
        "hard_error_summary.json",
        "raw_validation_mae.png",
        "transformed_value_loss.png",
        "value_bin_distribution.png",
        "normalization_scale.png",
        "action_distribution.png",
        "entropy_curves.png",
    ):
        assert (RUN_DIR / name).exists()


def test_legacy_raw_critic_disabled() -> None:
    audit = _json("legacy_value_path_disable_audit.json")
    assert audit["old_raw_scalar_critic_participates_in_loss"] is False
    assert audit["raw_mse_value_loss_used"] is False
    assert audit["main_value_loss"].startswith("symexp_twohot")


def test_legacy_target_critic_disabled() -> None:
    audit = _json("legacy_value_path_disable_audit.json")
    assert audit["old_manual_target_critic_participates_in_bootstrap"] is False
    assert audit["lambda_return_target_source"] == "value_stack_slow_value"


def test_only_one_slow_value_path_active() -> None:
    audit = _json("legacy_value_path_disable_audit.json")
    assert audit["dual_target_path_active"] is False


def test_value_only_stage_freezes_actors() -> None:
    manifest = _json("run_manifest.json")
    assert float(manifest["tactical_actor_parameter_update_norm"]) == 0.0
    assert float(manifest["motion_actor_parameter_update_norm"]) == 0.0
    assert float(manifest["value_head_parameter_update_norm"]) > 0.0


def test_twohot_target_inside_support() -> None:
    rows = _rows("value_bin_support_audit.csv")
    assert rows
    assert all(float(row["target_left_edge_bin_ratio"]) == 0.0 for row in rows)
    assert all(float(row["target_right_edge_bin_ratio"]) == 0.0 for row in rows)


def test_twohot_prediction_probability_sum() -> None:
    rows = _rows("value_bin_support_audit.csv")
    assert rows
    assert all(abs(float(row["probability_sum_error"])) <= 1e-5 for row in rows)
    assert all(row["invalid_value_distribution"] == "False" for row in rows)


def test_value_bins_not_all_at_edges() -> None:
    rows = _rows("value_bin_support_audit.csv")
    assert rows
    assert all(row["edge_saturation_detected"] == "False" for row in rows)
    assert max(float(row["prediction_edge_probability"]) for row in rows) < 0.02


def test_symlog_symexp_roundtrip() -> None:
    audit = _json("value_representation_audit.json")
    assert float(audit["symlog_inverse_max_error"]) < 1e-3
    assert audit["extreme_target_safe"] is True


def test_validation_does_not_update_norm_state() -> None:
    rows = _rows("normalization_state_history.csv")
    validation = [row for row in rows if row["split"] == "validation_seed42"]
    assert validation
    assert all(row["validation_updated_normalization"] == "False" for row in validation)
    manifest = _json("run_manifest.json")
    assert manifest["hard_error_counts"]["validation_normalization_update_count"] == 0


def test_checkpoint_restores_all_norm_states() -> None:
    manifest = _json("run_manifest.json")
    restore = _json("checkpoint_restore_audit.json")
    if manifest["joint_stage_skipped"]:
        assert restore["checkpoint_roundtrip_executed"] is False
        assert restore["skipped_reason"] == "stage_a_value_only_failed"
    else:
        assert restore["checkpoint_roundtrip_executed"] is True
        assert restore["normalization_state_restored"] is True


def test_raw_value_same_after_restore() -> None:
    manifest = _json("run_manifest.json")
    restore = _json("checkpoint_restore_audit.json")
    if manifest["joint_stage_skipped"]:
        assert restore["checkpoint_roundtrip_executed"] is False
    else:
        assert restore["raw_value_output_restored"] is True


def test_best_validation_step_is_after_zero() -> None:
    manifest = _json("run_manifest.json")
    if manifest["stage_a_value_only_passed"]:
        assert int(manifest["best_validation_step"]) > 0
    else:
        assert manifest["joint_stage_skipped"] is True
        assert manifest["ready_for_500_update_short_stability_validation"] is False


def test_world_model_remains_frozen() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["world_model_parameter_update_count"] == 0
    audit = _json("parameter_update_audit.json")
    assert audit["world_model_parameter_update_count"] == 0


def test_seed42_has_no_gradient() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["seed42_gradient_access_count"] == 0


def test_seed100_not_accessed() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["seed100_accessed"] is False
    assert manifest["hard_error_counts"]["seed100_access_count"] == 0


def test_wait_motion_gradient_zero() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["hard_error_counts"]["wait_motion_gradient_count"] == 0


def test_safety_denied_motion_gradient_zero() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["hard_error_counts"]["safety_denied_motion_gradient_count"] == 0


def test_no_forced_action_probability_floor() -> None:
    audit = _json("legacy_value_path_disable_audit.json")
    assert audit["raw_metrics_used_for"] == "logging_and_acceptance_only"
    motion_rows = _rows("motion_actor_training.csv")
    if motion_rows:
        probs = [
            float(row["accelerate_probability"]) + float(row["keep_probability"]) + float(row["decelerate_probability"]) + float(row["stop_probability"])
            for row in motion_rows
        ]
        assert all(np.isclose(value, 1.0, atol=1e-5) for value in probs)


def test_stage_a_failure_blocks_joint_training() -> None:
    manifest = _json("run_manifest.json")
    rows = _rows("value_only_calibration.csv")
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "validation_seed42"]
    assert manifest["stage_a_value_only_passed"] is False
    assert float(train[-1]["raw_mae"]) > float(train[0]["raw_mae"])
    assert float(val[-1]["raw_mae"]) > float(val[0]["raw_mae"])
    assert manifest["joint_stage_skipped"] is True
    assert _rows("value_stack_training.csv") == []


def test_all_value_stack_smoke_hard_errors_zero() -> None:
    summary = _json("hard_error_summary.json")
    counts = dict(summary["hard_error_counts"])
    assert counts.pop("stage_a_failed_count") == 1
    assert all(value == 0 for value in counts.values())
    assert summary["all_hard_errors_zero"] is False
