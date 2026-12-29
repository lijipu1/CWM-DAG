from __future__ import annotations

import csv
import json
import math
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/actor_critic_single_batch")
PREP_DIR = Path("outputs/vehicle_dreamer/actor_critic_preparation")


def _json(name: str, *, prep: bool = False) -> dict:
    root = PREP_DIR if prep else RUN_DIR
    return json.loads((root / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _last(name: str) -> dict[str, str]:
    rows = _rows(name)
    assert rows
    return rows[-1]


def test_best_world_model_checkpoint_is_step4750() -> None:
    freeze = _json("world_model_freeze_audit.json")
    manifest = _json("run_manifest.json")
    assert freeze["checkpoint_step"] == 4750
    assert manifest["world_model_checkpoint_step"] == 4750
    assert manifest["world_model_checkpoint"].endswith("best_checkpoint")


def test_world_model_is_frozen() -> None:
    freeze = _json("world_model_freeze_audit.json")
    audit = _json("parameter_update_audit.json")
    assert freeze["world_model_parameters_frozen"] is True
    assert freeze["world_model_parameter_sha256_before"] == freeze["world_model_parameter_sha256_after"]
    assert audit["world_model_parameter_update_count"] == 0
    assert audit["world_model_parameter_update_norm"] == 0.0


def test_only_authorized_icv_calls_actor() -> None:
    row = _last("action_mask_statistics.csv")
    assert float(row["actor_allowed_count"]) > 0
    assert float(row["unauthorized_count"]) == 0.0
    assert _json("run_manifest.json")["hard_error_counts"]["unauthorized_actor_call_count"] == 0


def test_hdv_never_calls_actor() -> None:
    assert _json("run_manifest.json")["hard_error_counts"]["hdv_actor_call_count"] == 0
    assert _json("batch_manifest.json")["hdv_sample_count"] == 0


def test_wait_masks_motion_actor() -> None:
    row = _last("motion_actor_log.csv")
    assert float(row["masked_sample_count"]) > 0
    assert float(row["wait_motion_gradient_norm"]) == 0.0
    assert _json("run_manifest.json")["hard_error_counts"]["wait_motion_action_count"] == 0


def test_wait_motion_gradient_is_zero() -> None:
    for row in _rows("motion_actor_log.csv"):
        assert float(row["wait_motion_gradient_norm"]) == 0.0
    assert _json("run_manifest.json")["hard_error_counts"]["wait_motion_gradient_count"] == 0


def test_safety_denied_motion_gradient_is_zero() -> None:
    mask = _last("action_mask_statistics.csv")
    assert float(mask["safety_denied_count"]) > 0
    for row in _rows("motion_actor_log.csv"):
        assert float(row["safety_denied_motion_gradient_norm"]) == 0.0
    assert _json("run_manifest.json")["hard_error_counts"]["safety_denied_motion_gradient_count"] == 0


def test_inside_vehicle_cannot_choose_wait() -> None:
    row = _last("action_mask_statistics.csv")
    assert float(row["inside_conflict_zone_count"]) > 0
    assert float(row["inside_wait_probability"]) == 0.0
    assert _json("run_manifest.json")["hard_error_counts"]["inside_vehicle_wait_action_count"] == 0


def test_imagined_action_masks_are_valid() -> None:
    for row in _rows("action_mask_statistics.csv"):
        assert row["at_least_one_legal_action"] == "True"
        assert float(row["illegal_tactical_probability"]) == 0.0
        assert float(row["illegal_motion_probability"]) == 0.0


def test_imagined_rollout_uses_no_future_state() -> None:
    for row in _rows("imagined_rollout_log.csv"):
        assert row["uses_future_state"] == "False"


def test_lambda_returns_are_finite() -> None:
    for row in _rows("lambda_return_statistics.csv"):
        for key in ("lambda_return_mean", "lambda_return_std", "lambda_return_min", "lambda_return_max"):
            assert math.isfinite(float(row[key]))


def test_tactical_actor_parameters_update() -> None:
    audit = _json("parameter_update_audit.json")
    assert audit["tactical_actor_changed_tensor_count"] > 0
    assert audit["tactical_actor_parameter_update_norm"] > 0


def test_motion_actor_parameters_update() -> None:
    audit = _json("parameter_update_audit.json")
    assert audit["motion_actor_changed_tensor_count"] > 0
    assert audit["motion_actor_parameter_update_norm"] > 0


def test_critic_parameters_update() -> None:
    audit = _json("parameter_update_audit.json")
    assert audit["critic_changed_tensor_count"] > 0
    assert audit["critic_parameter_update_norm"] > 0
    assert audit["target_critic_changed_tensor_count"] > 0


def test_world_model_parameters_do_not_update() -> None:
    assert _json("run_manifest.json")["world_model_parameter_update_norm"] == 0.0
    assert _json("run_manifest.json")["hard_error_counts"]["world_model_parameter_update_count"] == 0


def test_actor_probabilities_sum_to_one() -> None:
    t = _last("tactical_actor_log.csv")
    assert abs(float(t["wait_probability"]) + float(t["enter_probability"]) - 1.0) < 1e-5
    m = _last("motion_actor_log.csv")
    total = sum(float(m[key]) for key in ("accelerate_probability", "keep_probability", "decelerate_probability", "stop_probability"))
    assert abs(total - 1.0) < 1e-5


def test_illegal_action_probability_is_zero() -> None:
    assert _json("run_manifest.json")["hard_error_counts"]["illegal_tactical_action_count"] == 0
    assert _json("run_manifest.json")["hard_error_counts"]["illegal_motion_action_count"] == 0


def test_actor_critic_losses_are_finite() -> None:
    for name in ("tactical_actor_log.csv", "motion_actor_log.csv", "critic_log.csv"):
        for row in _rows(name):
            for value in row.values():
                if value not in {"", "True", "False"}:
                    assert math.isfinite(float(value))
    hard = _json("run_manifest.json")["hard_error_counts"]
    assert hard["nan_loss_count"] == 0
    assert hard["inf_loss_count"] == 0


def test_checkpoint_restores_both_actors() -> None:
    restore = _json("checkpoint_restore_audit.json")
    assert restore["checkpoint_roundtrip_executed"] is True
    assert restore["subprocess_returncode"] == 0
    assert restore["restored_both_actors"] is True


def test_checkpoint_restores_critic() -> None:
    restore = _json("checkpoint_restore_audit.json")
    assert restore["restored_critic"] is True
    assert restore["restored_optimizer_state"] is True
    assert restore["global_step_continuous"] is True


def test_seed100_not_accessed() -> None:
    manifest = _json("run_manifest.json")
    batch = _json("batch_manifest.json")
    assert manifest["seed100_accessed"] is False
    assert manifest["hard_error_counts"]["seed100_access_count"] == 0
    assert batch["seed100_used"] is False


def test_training_backend_is_gpu() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["backend"] == "gpu"
    assert any("cuda" in item.lower() for item in manifest["devices"])
    assert manifest["hard_error_counts"]["cpu_fallback_count"] == 0


def test_all_actor_critic_hard_errors_zero() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["all_hard_errors_zero"] is True
    assert all(value == 0 for value in manifest["hard_error_counts"].values())
    assert manifest["ready_for_small_subset_actor_critic_imagination_training"] is True

