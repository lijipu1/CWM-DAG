from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/value_stack_value_only_validation_250")
PREV_DIR = Path("outputs/vehicle_dreamer/value_stack_joint_smoke_100")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_value_only_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "training_history.csv",
        "seed42_validation_history.csv",
        "tactical_action_history.csv",
        "motion_action_history.csv",
        "actor_freeze_audit.json",
        "tactical_freeze_audit.json",
        "motion_freeze_audit.json",
        "bootstrap_history.csv",
        "slow_value_history.csv",
        "normalization_history.csv",
        "checkpoint_restore_audit.json",
        "hard_error_summary.json",
        "validation_raw_mae.png",
        "transformed_loss.png",
        "bootstrap_contribution.png",
        "online_slow_distance.png",
    ):
        assert (RUN_DIR / name).exists(), name


def test_value_only_resumes_from_step100_and_never_exceeds_step250() -> None:
    manifest = _json("run_manifest.json")
    prev = json.loads((PREV_DIR / "run_manifest.json").read_text(encoding="utf-8"))
    assert prev["actual_updates_completed"] == 100
    assert manifest["resumed_global_step"] == 100
    assert manifest["resumed_from_checkpoint"].endswith("value_stack_joint_smoke_100/final_checkpoint")
    assert manifest["target_global_step"] == 250
    assert 100 <= manifest["actual_final_global_step"] <= 250
    assert manifest["additional_updates_completed"] == manifest["actual_final_global_step"] - 100
    assert manifest["single_factor_change"] == "freeze_tactical_and_motion_actors_value_only"


def test_value_only_records_requested_eval_steps_until_stop() -> None:
    manifest = _json("run_manifest.json")
    expected = [step for step in [100, 110, 125, 150, 175, 200, 225, 250] if step <= manifest["actual_final_global_step"]]
    rows = _rows("training_history.csv")
    assert sorted({int(row["step"]) for row in rows}) == expected
    assert {row["split"] for row in rows} == {"train", "validation_seed42"}


def test_both_actors_fully_frozen() -> None:
    manifest = _json("run_manifest.json")
    audit = _json("actor_freeze_audit.json")
    rows = _rows("actor_freeze_audit.csv")
    assert audit["tactical_actor_hash_unchanged"] is True
    assert audit["motion_actor_hash_unchanged"] is True
    assert audit["fixed_input_tactical_probability_unchanged"] is True
    assert audit["fixed_input_motion_probability_unchanged"] is True
    assert audit["tactical_actor_parameter_update_norm"] == 0.0
    assert audit["motion_actor_parameter_update_norm"] == 0.0
    assert audit["actor_optimizer_step_delta"] == 0
    assert manifest["actor_freeze_audit"]["tactical_actor_hash_unchanged"] is True
    assert manifest["actor_freeze_audit"]["motion_actor_hash_unchanged"] is True
    assert all(float(row["tactical_actor_parameter_update_norm"]) == 0.0 for row in rows)
    assert all(float(row["motion_actor_parameter_update_norm"]) == 0.0 for row in rows)
    assert all(int(float(row["actor_optimizer_step_delta"])) == 0 for row in rows)


def test_value_stack_updates_while_actors_do_not() -> None:
    audit = _json("parameter_update_audit.json")
    assert float(audit["tactical_actor_parameter_update_norm"]) == 0.0
    assert float(audit["motion_actor_parameter_update_norm"]) == 0.0
    assert float(audit["value_head_parameter_update_norm"]) > 0.0
    assert float(audit["slow_value_parameter_update_norm"]) > 0.0


def test_value_only_checkpoint_at_step175_restores_required_states() -> None:
    manifest = _json("run_manifest.json")
    audit = _json("checkpoint_restore_audit.json")
    if manifest["actual_final_global_step"] < 175:
        assert audit["checkpoint_restore_audits"] == []
        return
    assert audit["all_checkpoint_restores_ok"] is True
    steps = {item["global_step"] for item in audit["checkpoint_restore_audits"]}
    assert steps == {175}
    item = audit["checkpoint_restore_audits"][0]
    assert item["all_required_states_present"] is True
    assert item["checkpoint_hash_matches_manifest"] is True
    assert item["tactical_actor_hash_unchanged"] is True
    assert item["motion_actor_hash_unchanged"] is True
    assert item["actor_optimizer_count_restored"] is True


def test_value_only_validation_boundaries_and_seed100() -> None:
    manifest = _json("run_manifest.json")
    usage = _json("dataset_usage_audit.json")
    heldout = _json("seed100_heldout_final.json")
    assert usage["seed100_accessed"] is False
    assert heldout["heldout_accessed"] is False
    assert manifest["seed100_accessed"] is False
    assert manifest["seed42_gradient_access_count"] == 0
    assert all(row["validation_updated_normalization"] == "False" for row in _rows("normalization_history.csv") if row["split"] == "validation_seed42")


def test_value_only_world_model_frozen_and_gpu() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["backend"] == "gpu"
    assert manifest["world_model_update_count"] == 0
    assert manifest["world_model_parameter_update_norm"] == 0.0


def test_value_only_records_bootstrap_and_slow_value_drift_decision() -> None:
    manifest = _json("run_manifest.json")
    boot = _rows("bootstrap_history.csv")
    slow = _rows("slow_value_history.csv")
    assert boot
    assert slow
    assert "value_only_validation_raw_mae_worsened" in manifest
    assert "value_only_bootstrap_ratio_increased" in manifest
    assert "value_only_online_slow_distance_increased" in manifest
    assert "root_narrows_to_value_slow_bootstrap_chain" in manifest


def test_all_value_only_hard_errors_zero() -> None:
    summary = _json("hard_error_summary.json")
    manifest = _json("run_manifest.json")
    assert summary["all_hard_errors_zero"] is True
    assert manifest["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())
