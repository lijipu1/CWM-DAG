from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/value_stack_stability_500")
PREV_DIR = Path("outputs/vehicle_dreamer/value_stack_joint_smoke_100")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_stability_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_from_100_audit.json",
        "dataset_usage_audit.json",
        "joint_training_500_updates.csv",
        "seed42_validation_history.csv",
        "seed100_heldout_final.json",
        "lambda_return_bootstrap_history.csv",
        "checkpoint_restore_audit.json",
        "checkpoint_manifest.json",
        "actor_probability_history.csv",
        "value_stack_diagnostics.csv",
        "hard_error_summary.json",
        "raw_validation_mae.png",
        "action_distribution.png",
        "actor_entropy.png",
        "online_slow_value_distance.png",
    ):
        assert (RUN_DIR / name).exists(), name


def test_stability_resumes_from_step_100_checkpoint() -> None:
    manifest = _json("run_manifest.json")
    audit = _json("resume_from_100_audit.json")
    prev = json.loads((PREV_DIR / "run_manifest.json").read_text(encoding="utf-8"))
    assert prev["actual_updates_completed"] == 100
    assert manifest["resumed_global_step"] == 100
    assert manifest["actual_final_global_step"] >= 100
    assert manifest["actual_final_global_step"] <= 500
    assert manifest["additional_updates_completed"] == manifest["actual_final_global_step"] - 100
    assert audit["ready_to_resume_from_step_100"] is True
    assert audit["checkpoint_hash_matches_manifest"] is True
    assert audit["value_stack_params_match_manifest"] is True
    assert audit["normalization_state_match_manifest"] is True


def test_stability_records_every_50_updates() -> None:
    rows = _rows("joint_training_500_updates.csv")
    manifest = _json("run_manifest.json")
    expected = [step for step in [100, 150, 200, 250, 300, 350, 400, 450, 500] if step <= manifest["actual_final_global_step"]]
    assert sorted({int(row["step"]) for row in rows}) == expected
    assert {row["split"] for row in rows} == {"train", "validation_seed42"}


def test_checkpoints_saved_and_restored_at_required_steps() -> None:
    audit = _json("checkpoint_restore_audit.json")
    manifest = _json("run_manifest.json")
    steps = {item["global_step"] for item in audit["checkpoint_restore_audits"]}
    expected = {step for step in {200, 300, 400, 500} if step <= manifest["actual_final_global_step"]}
    assert steps == expected
    assert audit["all_checkpoint_restores_ok"] is True
    for item in audit["checkpoint_restore_audits"]:
        assert item["all_required_states_present"] is True
        assert item["checkpoint_hash_matches_manifest"] is True
        assert item["contains_tactical_actor"] is True
        assert item["contains_motion_actor"] is True
        assert item["contains_value_stack"] is True
        assert item["contains_actor_optimizer"] is True
        assert item["contains_value_optimizer"] is True
        assert item["contains_normalization_state"] is True


def test_seed100_only_final_heldout_eval() -> None:
    manifest = _json("run_manifest.json")
    heldout = _json("seed100_heldout_final.json")
    usage = _json("dataset_usage_audit.json")
    assert manifest["seed100_accessed_before_final_step"] is False
    assert usage["heldout_seed100_loaded_before_final_step"] is False
    if manifest["actual_final_global_step"] == 500:
        assert heldout["heldout_accessed"] is True
        assert heldout["seed"] == 100
        assert heldout["heldout_updated_normalization"] is False
        assert heldout["heldout_test_used_for_tuning_count"] == 0
        assert float(heldout["raw_mae"]) < 100000.0
    else:
        assert heldout["heldout_accessed"] is False
        assert "training_stopped_at_" in heldout["skipped_reason"]


def test_value_prediction_and_validation_stable() -> None:
    manifest = _json("run_manifest.json")
    raw = _rows("raw_value_statistics.csv")
    val = [row for row in _rows("joint_training_500_updates.csv") if row["split"] == "validation_seed42"]
    if manifest["stopped_early"]:
        assert manifest["stop_reason"] == "validation_raw_mae_repeated_clear_worsening"
    else:
        assert float(manifest["final_validation_raw_mae"]) <= float(manifest["initial_validation_raw_mae"]) * 1.25
    assert max(abs(float(row["raw_prediction_std"])) for row in raw) < 1000.0
    assert max(float(row["raw_mae"]) for row in val) < 100000.0


def test_actor_probabilities_not_collapsed() -> None:
    manifest = _json("run_manifest.json")
    probs = manifest["final_motion_probabilities"]
    assert max(float(manifest["final_tactical_wait_probability"]), float(manifest["final_tactical_enter_probability"])) <= 0.98
    assert max(float(value) for value in probs.values()) <= 0.95
    assert float(manifest["final_tactical_entropy"]) > 1e-4
    assert float(manifest["final_motion_entropy"]) > 1e-4


def test_slow_value_and_normalization_are_stable() -> None:
    slow = _rows("slow_value_history.csv")
    norm = _rows("normalization_state_history.csv")
    assert max(abs(float(row["online_slow_value_mean_distance"])) for row in slow) < 10.0
    assert all(float(row["return_norm_scale"]) > 0 for row in norm)
    assert all(row["validation_updated_normalization"] == "False" for row in norm if row["split"] == "validation_seed42")


def test_world_model_frozen_and_boundaries_zero() -> None:
    manifest = _json("run_manifest.json")
    rows = _rows("actor_probability_history.csv")
    assert manifest["world_model_update_count"] == 0
    assert manifest["world_model_parameter_update_norm"] == 0.0
    assert manifest["seed42_gradient_access_count"] == 0
    assert all(abs(float(row.get("illegal_tactical_probability", 0.0) or 0.0)) <= 1e-6 for row in rows)


def test_all_stability_hard_errors_zero() -> None:
    summary = _json("hard_error_summary.json")
    manifest = _json("run_manifest.json")
    assert summary["all_hard_errors_zero"] is True
    assert manifest["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())
    assert manifest["ready_for_next_training_stage"] is (not manifest["stopped_early"])
