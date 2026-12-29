from __future__ import annotations

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "world_model_single_batch"


def test_single_batch_uses_train_seeds_only() -> None:
    batch = _json("batch_manifest.json")
    assert batch["train_seeds_only"] == [7, 13, 21]
    assert batch["validation_seed_used_count"] == 0
    assert batch["heldout_test_seed_used_count"] == 0
    assert all("seed42" not in row["scenario_id"] and "seed100" not in row["scenario_id"] for row in batch["selected_sequences"])


def test_fixed_batch_is_reproducible() -> None:
    batch = _json("batch_manifest.json")
    assert batch["selection_seed"] == 7
    assert batch["batch_sha256"] == "cd5633c1cc2c4fbc28ca3dce191abc4836d92052be8f9006098f0fffbeef3ae6"


def test_sequences_do_not_cross_segments() -> None:
    status = _status()
    assert status["hard_error_counts"]["cross_segment_sequence_count"] == 0


def test_sequences_do_not_cross_episodes() -> None:
    status = _status()
    assert status["hard_error_counts"]["cross_episode_sequence_count"] == 0


def test_wait_motion_is_masked() -> None:
    batch = _json("batch_manifest.json")
    assert batch["tactical_action_distribution"]["WAIT"] == batch["motion_mask_distribution"]["0"]
    assert _status()["hard_error_counts"]["wait_motion_action_count"] == 0


def test_action_observation_time_alignment() -> None:
    alignment = _json("batch_manifest.json")["action_observation_alignment"]
    assert alignment["min_next_minus_current_seconds"] == 0.2
    assert alignment["max_next_minus_current_seconds"] == 0.2
    assert alignment["all_next_observations_after_current"] is True


def test_masked_reconstruction_loss() -> None:
    rows = _field_rows()
    assert len(rows) == 30
    assert any(float(row["mask_coverage"]) < 1.0 for row in rows)
    assert _status()["hard_error_counts"]["invalid_reconstruction_mask_count"] == 0


def test_semantic_missing_not_supervised_as_zero() -> None:
    rows = _field_rows()
    sparse = {row["field"]: row for row in rows if float(row["mask_coverage"]) < 0.1}
    assert "leader_gap" in sparse
    assert int(sparse["leader_gap"]["valid_sample_count"]) < 512


def test_world_model_parameters_update() -> None:
    audit = _json("parameter_update_audit.json")
    assert audit["world_model_only_optimizer"] is True
    assert audit["world_model_parameter_update_count"] > 0
    assert audit["parameter_l2_delta"] > 0


def test_actor_parameters_do_not_update() -> None:
    audit = _json("parameter_update_audit.json")
    assert audit["actor_parameter_keys_present"] == []
    assert audit["actor_parameter_update_count"] == 0


def test_critic_parameters_do_not_update() -> None:
    audit = _json("parameter_update_audit.json")
    assert audit["critic_parameter_keys_present"] == []
    assert audit["critic_parameter_update_count"] == 0


def test_single_batch_total_loss_decreases() -> None:
    status = _status()
    assert status["final_total_model_loss"] < status["initial_total_model_loss"]
    assert status["total_loss_decrease_percent"] > 0


def test_single_batch_reconstruction_loss_decreases() -> None:
    changes = _json("loss_summary.json")["changes"]
    assert changes["reconstruction_loss"]["final"] < changes["reconstruction_loss"]["initial"]


def test_reward_prediction_improves() -> None:
    changes = _json("loss_summary.json")["changes"]
    assert changes["reward_loss"]["final"] < changes["reward_loss"]["initial"]
    assert changes["reward_loss"]["decrease_percent"] > 0


def test_continuation_prediction_improves() -> None:
    changes = _json("loss_summary.json")["changes"]
    assert changes["continuation_loss"]["final"] < changes["continuation_loss"]["initial"]
    assert changes["continuation_mae_eval"]["final"] < changes["continuation_mae_eval"]["initial"]


def test_losses_are_finite() -> None:
    summary = _json("loss_summary.json")
    assert summary["all_loss_values_finite"] is True
    for row in _training_rows():
        assert all(row[key] not in {"nan", "inf", "-inf"} for key in row)


def test_gradients_are_finite() -> None:
    with (RUN_DIR / "gradient_statistics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert all(float(row["gradient_norm"]) > 0 for row in rows)
    assert _status()["hard_error_counts"]["gradient_overflow_count"] == 0


def test_checkpoint_restores_world_model() -> None:
    ckpt = _json("checkpoint_manifest.json")
    final = ckpt["final_checkpoint"]
    assert final["contains_encoder"] is True
    assert final["contains_rssm"] is True
    assert final["contains_decoder"] is True
    assert final["contains_reward_head"] is True
    assert final["contains_continuation_head"] is True


def test_checkpoint_restores_optimizer() -> None:
    restore = _json("checkpoint_restore_audit.json")
    assert restore["restored_optimizer_state"] is True


def test_checkpoint_step_continuity() -> None:
    restore = _json("checkpoint_restore_audit.json")
    assert restore["restored_global_step"] == 25
    assert restore["global_step_after_resume"] == 33
    assert restore["global_step_continuous"] is True


def test_training_backend_remains_gpu() -> None:
    status = _status()
    assert status["backend"] == "gpu"
    assert status["devices"] == ["cuda:0"]
    assert status["hard_error_counts"]["cpu_fallback_count"] == 0


def test_no_validation_or_test_data_used() -> None:
    status = _status()
    assert status["hard_error_counts"]["validation_data_used_count"] == 0
    assert status["hard_error_counts"]["heldout_test_used_count"] == 0


def test_all_single_batch_hard_errors_zero() -> None:
    status = _status()
    assert status["all_hard_errors_zero"] is True
    assert all(value == 0 for value in status["hard_error_counts"].values())


def _status() -> dict:
    return _json("single_batch_status.json")


def _json(name: str) -> dict:
    path = RUN_DIR / name
    assert path.exists(), f"Missing expected single-batch artifact: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _field_rows() -> list[dict[str, str]]:
    with (RUN_DIR / "field_reconstruction_errors.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _training_rows() -> list[dict[str, str]]:
    with (RUN_DIR / "training_log.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

