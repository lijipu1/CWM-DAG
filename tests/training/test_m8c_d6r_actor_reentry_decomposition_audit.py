from __future__ import annotations

import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/m8c_d6r_actor_reentry_decomposition_audit")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def test_d6r_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "stage0_evaluation_path_audit.json",
        "stage0_metric_comparison.csv",
        "stage1_dynamic_frozen_actor_audit.json",
        "stage2_actor_optimizer_ab_audit.json",
        "stage3_actor_branch_audit.json",
        "root_cause_ranking.json",
        "hard_error_summary.json",
        "d6r_actor_reentry_decomposition_summary_zh.md",
    ):
        assert (RUN_DIR / name).exists(), name


def test_d6r_stage0_compares_same_checkpoint_without_updates() -> None:
    audit = _json("stage0_evaluation_path_audit.json")
    assert audit["d5b_checkpoint_global_step"] == 125
    assert audit["d6_initial_global_step"] == 125
    assert audit["support_metadata_match"] is True
    assert audit["value_params_source_same_checkpoint"] is True
    assert audit["optimizer_update_count"] == 0
    assert audit["world_model_update_count"] == 0
    assert audit["seed100_access_count"] == 0
    assert audit["sumo_access_count"] == 0


def test_d6r_raw_metrics_and_pure_ce_are_consistent() -> None:
    audit = _json("stage0_evaluation_path_audit.json")
    assert audit["raw_mae_consistent"] is True
    assert audit["prediction_mean_consistent"] is True
    assert audit["prediction_bias_consistent"] is True
    assert audit["pure_ce_consistent"] is True
    assert audit["slow_regularization_consistent"] is True
    assert audit["total_value_loss_consistent"] is True
    assert audit["tail_raw_contribution_consistent"] is True


def test_d6r_detects_user_facing_metric_name_mismatch() -> None:
    audit = _json("stage0_evaluation_path_audit.json")
    assert audit["d5b_logged_value_ce"] == audit["d6_logged_value_distribution_loss"]
    assert audit["d5b_logged_total_loss"] == audit["d6_logged_transformed_value_loss"]
    assert audit["user_facing_transformed_ce_field_consistent"] is False
    assert audit["bootstrap_ratio_same_field_consistent"] is False
    assert "logging/metric naming mismatch" in audit["primary_stage0_finding"]


def test_d6r_stops_after_stage0_and_does_not_run_actor_diagnostics() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["stage0_pass"] is False
    assert manifest["stage0_stop_required"] is True
    assert manifest["stage1_executed"] is False
    assert manifest["stage2_executed"] is False
    assert manifest["stage3_executed"] is False
    assert manifest["d7_executed"] is False
    for name in ("stage1_dynamic_frozen_actor_audit.json", "stage2_actor_optimizer_ab_audit.json", "stage3_actor_branch_audit.json"):
        assert _json(name)["skipped"] is True


def test_d6r_root_cause_ranking_prioritizes_metric_path() -> None:
    root = _json("root_cause_ranking.json")
    assert root["stage0_result"] == "FAIL_STOP"
    assert root["ranked_causes_based_on_executed_evidence"][0]["cause"] == "evaluation_metric_path_inconsistency"
    assert root["final_classification_under_user_options"] == "1. evaluation/metric path不一致"
    assert root["d6_raw_mae_degradation_explained"] is False


def test_all_d6r_hard_errors_zero() -> None:
    hard = _json("hard_error_summary.json")
    assert hard["all_hard_errors_zero"] is True
    assert all(value == 0 for value in hard["hard_error_counts"].values())
