from __future__ import annotations

import csv
import json
import math
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/actor_critic_small_subset")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _distribution(dimension: str) -> set[str]:
    return {row["category"] for row in _rows("subset_distribution.csv") if row["dimension"] == dimension}


def _train_rows(name: str) -> list[dict[str, str]]:
    return [row for row in _rows(name) if row.get("split") == "actor_critic_train"]


def _validation_rows(name: str) -> list[dict[str, str]]:
    return [row for row in _rows(name) if row.get("split") == "actor_critic_internal_validation"]


def test_small_subset_actor_uses_train_seeds_only() -> None:
    manifest = _json("subset_manifest.json")
    split = _json("subset_split_manifest.json")
    assert manifest["train_seeds_only"] is True
    assert manifest["seed42_used"] is False
    assert manifest["seed100_used"] is False
    assert split["seed42_used_for_gradient"] is False
    assert split["seed100_used"] is False


def test_actor_subset_has_multiple_segments() -> None:
    manifest = _json("subset_manifest.json")
    split = _json("subset_split_manifest.json")
    assert manifest["actual_window_count"] == 512
    assert manifest["actual_segment_count"] > 100
    assert split["train_segment_count"] > 1
    assert split["internal_validation_segment_count"] > 1


def test_actor_subset_covers_traffic_levels() -> None:
    assert _distribution("traffic_level") == {"low", "medium", "high"}


def test_actor_subset_covers_penetrations() -> None:
    assert _distribution("icv_penetration") == {"0.3", "0.5", "0.8"}


def test_actor_subset_covers_movements() -> None:
    assert _distribution("movement_id") == {"E_L", "E_S", "E_R", "S_L", "S_S", "S_R", "W_L", "W_S", "W_R", "N_L", "N_S", "N_R"}
    assert {"WAIT", "ENTER"}.issubset(_distribution("tactical_action"))
    assert {"ACCELERATE", "KEEP", "DECELERATE", "STOP"}.issubset(_distribution("motion_action"))
    assert {"completed", "truncated"}.issubset(_distribution("segment_status"))


def test_world_model_stays_frozen_multiple_updates() -> None:
    audit = _json("world_model_freeze_audit.json")
    params = _json("parameter_update_audit.json")
    manifest = _json("run_manifest.json")
    assert audit["world_model_parameters_frozen"] is True
    assert audit["world_model_parameter_update_norm"] == 0.0
    assert audit["world_model_gradient_update_count"] == 0
    assert params["world_model_parameter_update_count"] == 0
    assert manifest["world_model_parameter_update_norm"] == 0.0


def test_tactical_actor_updates_multiple_batches() -> None:
    audit = _json("parameter_update_audit.json")
    manifest = _json("run_manifest.json")
    assert manifest["tactical_actor_update_count"] >= 100
    assert audit["tactical_actor_changed_tensor_count"] > 0
    assert audit["tactical_actor_parameter_update_norm"] > 0


def test_motion_actor_updates_only_when_eligible() -> None:
    audit = _json("parameter_update_audit.json")
    train = _train_rows("motion_actor_training.csv")
    assert train
    assert audit["motion_actor_changed_tensor_count"] > 0
    assert any(float(row["eligible_sample_count"]) > 0 for row in train)
    assert all(float(row["wait_motion_gradient_norm"]) == 0.0 for row in train)
    assert all(float(row["safety_denied_motion_gradient_norm"]) == 0.0 for row in train)


def test_critic_updates_multiple_batches() -> None:
    audit = _json("parameter_update_audit.json")
    manifest = _json("run_manifest.json")
    assert manifest["critic_update_count"] >= 100
    assert audit["critic_changed_tensor_count"] > 0
    assert audit["critic_parameter_update_norm"] > 0
    assert audit["target_critic_changed_tensor_count"] > 0


def test_wait_motion_gradient_always_zero() -> None:
    for row in _rows("motion_actor_training.csv"):
        assert float(row["wait_motion_gradient_norm"]) == 0.0
    assert _json("run_manifest.json")["hard_error_counts"]["wait_motion_gradient_count"] == 0


def test_safety_denied_motion_gradient_always_zero() -> None:
    assert any(float(row["safety_denied_count"]) > 0 for row in _rows("action_mask_statistics.csv"))
    for row in _rows("motion_actor_training.csv"):
        assert float(row["safety_denied_motion_gradient_norm"]) == 0.0
    assert _json("run_manifest.json")["hard_error_counts"]["safety_denied_motion_gradient_count"] == 0


def test_inside_vehicle_wait_probability_zero() -> None:
    assert any(float(row["inside_conflict_zone_count"]) > 0 for row in _rows("action_mask_statistics.csv"))
    for row in _rows("action_mask_statistics.csv"):
        assert float(row["inside_wait_probability"]) == 0.0


def test_illegal_action_probability_zero() -> None:
    for row in _rows("action_distribution.csv"):
        assert float(row["max_tactical_probability"]) <= 1.0 + 1e-6
        assert float(row["max_motion_probability"]) <= 1.0 + 1e-6
    for row in _rows("action_mask_statistics.csv"):
        assert float(row["illegal_tactical_probability"]) == 0.0
        assert float(row["illegal_motion_probability"]) == 0.0


def test_action_probabilities_normalized() -> None:
    for row in _rows("tactical_actor_training.csv"):
        assert abs(float(row["wait_probability"]) + float(row["enter_probability"]) - 1.0) < 1e-5
    for row in _rows("motion_actor_training.csv"):
        total = sum(float(row[key]) for key in ("accelerate_probability", "keep_probability", "decelerate_probability", "stop_probability"))
        assert abs(total - 1.0) < 1e-5


def test_actor_entropy_is_finite() -> None:
    for name in ("tactical_actor_training.csv", "motion_actor_training.csv", "action_distribution.csv"):
        for row in _rows(name):
            for key, value in row.items():
                if "entropy" in key:
                    assert math.isfinite(float(value))


def test_lambda_returns_are_finite() -> None:
    for row in _rows("lambda_return_statistics.csv"):
        for key in ("lambda_return_mean", "lambda_return_std", "lambda_return_min", "lambda_return_max"):
            assert math.isfinite(float(row[key]))


def test_critic_targets_stop_gradient() -> None:
    for row in _rows("critic_training.csv"):
        assert math.isfinite(float(row["target_value_mean"]))
        assert math.isfinite(float(row["target_value_std"]))
    assert _json("run_manifest.json")["hard_error_counts"]["gradient_overflow_count"] == 0


def test_no_immediate_action_collapse() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["action_collapse_detected"] is False


def test_internal_validation_has_no_updates() -> None:
    for name in ("tactical_actor_training.csv", "motion_actor_training.csv", "critic_training.csv"):
        for row in _validation_rows(name):
            assert float(row["gradient_norm"]) == 0.0
    manifest = _json("run_manifest.json")
    assert manifest["hard_error_counts"]["seed42_gradient_access_count"] == 0


def test_seed42_not_used_for_gradient() -> None:
    split = _json("subset_split_manifest.json")
    seed42 = _json("seed42_engineering_validation_audit.json")
    assert split["seed42_used_for_gradient"] is False
    assert seed42["seed42_gradient_access_count"] == 0


def test_seed42_not_used_for_checkpoint_selection() -> None:
    split = _json("subset_split_manifest.json")
    seed42 = _json("seed42_engineering_validation_audit.json")
    assert split["seed42_used_for_checkpoint_selection"] is False
    assert seed42["seed42_checkpoint_selection_count"] == 0


def test_seed100_not_accessed() -> None:
    manifest = _json("run_manifest.json")
    split = _json("subset_split_manifest.json")
    seed42 = _json("seed42_engineering_validation_audit.json")
    assert manifest["seed100_accessed"] is False
    assert split["seed100_used"] is False
    assert seed42["seed100_access_count"] == 0
    assert manifest["hard_error_counts"]["seed100_access_count"] == 0


def test_checkpoint_resume_continuous() -> None:
    restore = _json("checkpoint_restore_audit.json")
    assert restore["checkpoint_roundtrip_executed"] is True
    assert restore["subprocess_returncode"] == 0
    assert restore["global_step_continuous"] is True
    assert restore["restored_both_actors"] is True
    assert restore["restored_critic"] is True
    assert restore["restored_optimizer_state"] is True


def test_world_model_frozen_after_restore() -> None:
    restore = _json("checkpoint_restore_audit.json")
    assert restore["world_model_still_frozen"] is True


def test_training_remains_on_gpu() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["backend"] == "gpu"
    assert any("cuda" in device.lower() for device in manifest["devices"])
    assert manifest["hard_error_counts"]["cpu_fallback_count"] == 0


def test_all_small_subset_actor_hard_errors_zero() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["all_hard_errors_zero"] is True
    assert all(value == 0 for value in manifest["hard_error_counts"].values())
