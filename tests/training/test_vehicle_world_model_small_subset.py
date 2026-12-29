from __future__ import annotations

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "world_model_small_subset"


def test_small_subset_uses_train_seeds_only() -> None:
    manifest = _json("subset_manifest.json")
    assert manifest["train_seeds_only"] == [7, 13, 21]
    assert manifest["seed42_used_count"] == 0
    assert manifest["seed100_used_count"] == 0
    assert all("seed42" not in row["scenario_id"] and "seed100" not in row["scenario_id"] for row in manifest["selected_windows"])


def test_small_subset_has_multiple_segments() -> None:
    manifest = _json("subset_manifest.json")
    status = _status()
    segment_ids = {row["segment_id"] for row in manifest["selected_windows"]}
    assert manifest["selected_segment_count"] == 256
    assert len(segment_ids) == 256
    assert status["transition_count"] == 8192


def test_small_subset_covers_traffic_levels() -> None:
    coverage = _json("subset_manifest.json")["coverage"]
    assert coverage["covers_required_traffic_levels"] is True
    assert set(coverage["traffic_levels"]) == {"low", "medium", "high"}


def test_small_subset_covers_penetrations() -> None:
    coverage = _json("subset_manifest.json")["coverage"]
    assert coverage["covers_required_penetrations"] is True
    assert set(coverage["icv_penetrations"]) == {"0.3", "0.5", "0.8"}


def test_small_subset_covers_movements() -> None:
    coverage = _json("subset_manifest.json")["coverage"]
    assert coverage["covers_all_12_movements"] is True
    assert set(coverage["movement_ids"]) == {"E_L", "E_S", "E_R", "S_L", "S_S", "S_R", "W_L", "W_S", "W_R", "N_L", "N_S", "N_R"}


def test_subset_split_has_no_segment_overlap() -> None:
    split = _json("subset_split_manifest.json")
    assert split["no_segment_overlap"] is True
    assert split["no_index_overlap"] is True
    assert split["subset_train_segment_count"] + split["subset_validation_segment_count"] == 256


def test_sequence_boundaries_preserved() -> None:
    manifest = _json("subset_manifest.json")
    for row in manifest["selected_windows"]:
        assert row["segment_id"].startswith(row["episode_id"])
        assert row["end_index"] - row["start_index"] + 1 == manifest["sequence_length"]
        assert row["end_index"] < row["row_count"]
    hard = _status()["hard_error_counts"]
    assert hard["cross_segment_sequence_count"] == 0
    assert hard["cross_episode_sequence_count"] == 0


def test_wait_motion_remains_masked() -> None:
    dist = _json("subset_manifest.json")["small_subset_transition_distribution"]
    assert dist["tactical_action"]["WAIT"] == dist["motion_action"]["None"]
    assert _status()["hard_error_counts"]["wait_motion_action_count"] == 0


def test_world_model_updates_on_multiple_batches() -> None:
    audit = _json("parameter_update_audit.json")
    status = _status()
    assert status["max_steps"] == 1000
    assert audit["world_model_only_optimizer"] is True
    assert audit["world_model_parameter_update_count"] > 0


def test_actor_stays_frozen() -> None:
    audit = _json("parameter_update_audit.json")
    assert audit["actor_parameter_keys_present"] == []
    assert audit["actor_parameter_update_count"] == 0


def test_critic_stays_frozen() -> None:
    audit = _json("parameter_update_audit.json")
    assert audit["critic_parameter_keys_present"] == []
    assert audit["critic_parameter_update_count"] == 0


def test_small_subset_train_loss_decreases() -> None:
    status = _status()
    assert status["final_train_total_model_loss"] < status["initial_train_total_model_loss"]
    assert status["train_total_loss_decrease_percent"] > 0


def test_small_subset_reward_mae_improves() -> None:
    status = _status()
    assert status["train_reward_mae_final"] < status["train_reward_mae_initial"]
    assert status["subset_validation_reward_mae_final"] < status["subset_validation_reward_mae_initial"]


def test_small_subset_continuation_improves() -> None:
    summary = _json("loss_summary.json")
    assert summary["subset_train"]["changes"]["continuation_mae_eval"]["final"] < summary["subset_train"]["changes"]["continuation_mae_eval"]["initial"]
    assert summary["subset_validation"]["changes"]["continuation_mae_eval"]["final"] < summary["subset_validation"]["changes"]["continuation_mae_eval"]["initial"]


def test_multistep_rollout_has_no_future_input() -> None:
    rows = _rows("rollout_metrics.csv")
    assert rows
    assert all(row["uses_future_observation_as_input"] == "False" for row in rows)


def test_rollout_metrics_have_all_horizons() -> None:
    rows = _rows("rollout_metrics.csv")
    for split in {row["split"] for row in rows}:
        horizons = {int(row["horizon"]) for row in rows if row["split"] == split}
        assert horizons == {1, 3, 5, 10, 15}


def test_field_metrics_respect_validity_mask() -> None:
    rows = _rows("field_reconstruction_errors.csv")
    sparse = [row for row in rows if row["field"] == "leader_gap" and row["split"] == "subset_train"]
    assert sparse
    assert 0 < int(sparse[0]["valid_sample_count"]) < 6560
    assert float(sparse[0]["mask_coverage"]) < 0.1
    speed = [row for row in rows if row["field"] == "speed" and row["split"] == "subset_validation"][0]
    assert float(speed["final_mae"]) < float(speed["initial_mae"])


def test_checkpoint_resume_is_continuous() -> None:
    restore = _json("checkpoint_restore_audit.json")
    assert restore["checkpoint_roundtrip_executed"] is True
    assert restore["restored_global_step"] == 500
    assert restore["global_step_after_resume"] == 508
    assert restore["global_step_continuous"] is True
    assert restore["restored_optimizer_state"] is True


def test_seed42_is_not_used() -> None:
    status = _status()
    assert status["hard_error_counts"]["seed42_used_count"] == 0


def test_seed100_is_not_used() -> None:
    status = _status()
    assert status["hard_error_counts"]["seed100_used_count"] == 0


def test_training_remains_on_gpu() -> None:
    status = _status()
    assert status["backend"] == "gpu"
    assert status["devices"] == ["cuda:0"]
    assert status["hard_error_counts"]["cpu_fallback_count"] == 0


def test_all_small_subset_hard_errors_zero() -> None:
    status = _status()
    assert status["all_hard_errors_zero"] is True
    assert all(value == 0 for value in status["hard_error_counts"].values())


def _status() -> dict:
    return _json("small_subset_status.json")


def _json(name: str) -> dict:
    path = RUN_DIR / name
    assert path.exists(), f"Missing expected small-subset artifact: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    path = RUN_DIR / name
    assert path.exists(), f"Missing expected small-subset CSV: {path}"
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
