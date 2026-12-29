from __future__ import annotations

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "world_model_full_offline"


def test_full_training_uses_only_train_seeds() -> None:
    audit = _json("dataset_usage_audit.json")
    hard = _status()["hard_error_counts"]
    assert audit["train"]["seeds"] == [7, 13, 21]
    assert audit["train"]["transition_count"] == 481530
    assert hard["seed100_training_access_count"] == 0


def test_seed42_only_used_for_validation() -> None:
    audit = _json("dataset_usage_audit.json")
    hard = _status()["hard_error_counts"]
    assert audit["validation"]["seeds"] == [42]
    assert audit["validation"]["transition_count"] == 161203
    assert hard["seed100_validation_access_count"] == 0


def test_seed100_inaccessible_before_model_freeze() -> None:
    audit = _json("dataset_usage_audit.json")
    heldout = _json("heldout_test_access_audit.json")
    assert audit["heldout_test_accessed_before_model_freeze"] is False
    assert heldout["heldout_accessed"] is True
    assert heldout["parameter_updates_after_heldout_read"] == 0
    assert heldout["heldout_test_used_for_tuning_count"] == 0


def test_full_sequences_preserve_segment_boundaries() -> None:
    audit = _json("dataset_usage_audit.json")
    hard = _status()["hard_error_counts"]
    assert audit["sequence_cross_segment_allowed"] is False
    assert hard["cross_segment_sequence_count"] == 0


def test_full_sequences_preserve_episode_boundaries() -> None:
    audit = _json("dataset_usage_audit.json")
    hard = _status()["hard_error_counts"]
    assert audit["sequence_cross_episode_allowed"] is False
    assert hard["cross_episode_sequence_count"] == 0


def test_main_training_starts_from_random_initialization() -> None:
    init = _json("initialization_audit.json")
    assert init["main_experiment_initialization"] == "random"
    assert init["diagnostic_checkpoint_loaded"] is False
    assert init["single_batch_checkpoint_loaded"] is False
    assert init["small_subset_checkpoint_loaded"] is False


def test_world_model_updates_full_replay() -> None:
    status = _status()
    audit = _json("parameter_update_audit.json")
    assert status["max_updates"] == 5000
    assert status["world_model_parameter_changed"] is True
    assert audit["world_model_parameter_update_count"] > 0


def test_actor_remains_frozen() -> None:
    audit = _json("parameter_update_audit.json")
    assert audit["actor_parameter_keys_present"] == []
    assert audit["actor_parameter_update_count"] == 0


def test_critic_remains_frozen() -> None:
    audit = _json("parameter_update_audit.json")
    assert audit["critic_parameter_keys_present"] == []
    assert audit["critic_parameter_update_count"] == 0


def test_validation_runs_at_expected_interval() -> None:
    rows = _rows("validation_log.csv")
    steps = sorted({int(row["step"]) for row in rows})
    assert steps[0] == 0
    assert steps[-1] == 5000
    assert all(step % 250 == 0 for step in steps if step != 0)


def test_checkpoint_selected_without_test_data() -> None:
    status = _status()
    heldout = _json("heldout_test_access_audit.json")
    assert status["best_step"] == 4750
    assert heldout["heldout_test_used_for_tuning_count"] == 0
    assert heldout["parameter_updates_after_heldout_read"] == 0


def test_rollout_horizons_use_same_start_sequences() -> None:
    audit = _json("rollout_evaluation_audit.json")
    assert audit["same_start_sequences_for_all_horizons"] is True
    assert audit["horizons"] == [1, 3, 5, 10, 15]


def test_rollout_horizons_use_consistent_mask_denominator() -> None:
    audit = _json("rollout_evaluation_audit.json")
    assert "same field-level mask rule" in audit["validity_mask_rule"]
    assert audit["future_observation_used_as_rollout_input"] is False


def test_field_metrics_respect_validity_mask() -> None:
    rows = _rows("field_reconstruction_errors.csv")
    leader = [row for row in rows if row["split"] == "validation_seed42" and row["field"] == "leader_gap"][0]
    speed = [row for row in rows if row["split"] == "validation_seed42" and row["field"] == "speed"][0]
    assert 0 < float(leader["mask_coverage"]) < 1
    assert float(speed["mask_coverage"]) == 1.0


def test_kl_latent_statistics_generated() -> None:
    rows = _rows("kl_latent_statistics.csv")
    assert {row["metric"] for row in rows} == {"dynamics_KL", "representation_KL"}
    assert all(int(row["active_latent_unit_count"]) > 0 for row in rows)
    assert all(row["posterior_collapse_detected"] == "False" for row in rows)


def test_checkpoint_cross_process_restore() -> None:
    restore = _json("checkpoint_restore_audit.json")
    assert restore["checkpoint_roundtrip_executed"] is True
    assert restore["restored_global_step"] == 500
    assert restore["global_step_after_resume"] == 508
    assert restore["global_step_continuous"] is True
    assert restore["restored_optimizer_state"] is True


def test_heldout_evaluated_once_after_freeze() -> None:
    heldout = _json("heldout_test_access_audit.json")
    rows = _rows("heldout_test_metrics.csv")
    assert heldout["heldout_accessed"] is True
    assert heldout["heldout_window_count"] == 5885
    assert rows
    assert heldout["heldout_test_used_for_tuning_count"] == 0


def test_no_nan_or_inf() -> None:
    status = _status()
    for row in _rows("training_log.csv"):
        assert row["total_model_loss"] not in {"nan", "inf", "-inf"}
    assert status["hard_error_counts"]["nan_loss_count"] == 0
    assert status["hard_error_counts"]["inf_loss_count"] == 0


def test_training_backend_remains_gpu() -> None:
    status = _status()
    assert status["backend"] == "gpu"
    assert status["devices"] == ["cuda:0"]
    assert status["hard_error_counts"]["cpu_fallback_count"] == 0


def test_all_full_offline_hard_errors_zero() -> None:
    status = _status()
    assert status["all_hard_errors_zero"] is True
    assert all(value == 0 for value in status["hard_error_counts"].values())


def _status() -> dict:
    return _json("full_offline_status.json")


def _json(name: str) -> dict:
    path = RUN_DIR / name
    assert path.exists(), f"Missing expected full-offline artifact: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    path = RUN_DIR / name
    assert path.exists(), f"Missing expected full-offline CSV: {path}"
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
