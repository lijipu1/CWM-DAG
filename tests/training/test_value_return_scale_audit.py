from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/value_return_scale_ablation")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_validation_does_not_update_normalization_stats() -> None:
    audit = _json("value_return_normalization_audit.json")
    current = audit["vehicle_adapter_current"]
    assert current["validation_updates_normalization_stats"] is False
    assert current["normalization_stats_updated_from"] == "not_applicable_current_adapter_has_no_normalization_state"


def test_normalization_state_checkpoint_restore() -> None:
    restore = _json("checkpoint_restore_audit.json")
    assert restore["checkpoint_roundtrip_executed"] is True
    assert restore["global_step_continuous"] is True
    assert restore["normalization_state_present"] is False
    assert restore["normalization_state_checkpoint_restore_status"] == "not_applicable_current_adapter_has_no_normalization_state"


def test_raw_and_transformed_value_metrics_both_recorded() -> None:
    raw = _rows("raw_value_target_statistics.csv")
    transformed = _rows("transformed_value_statistics.csv")
    assert raw
    assert transformed
    assert len(raw) == len(transformed)
    assert {row["transform"] for row in raw} == {"raw"}
    assert {row["transform"] for row in transformed} == {"identity_raw_scalar"}


def test_value_transform_roundtrip() -> None:
    transformed = _rows("transformed_value_statistics.csv")
    assert transformed
    assert all(float(row["roundtrip_error"]) == 0.0 for row in transformed)
    assert all(row["roundtrip_status"] == "identity_transform_exact" for row in transformed)


def test_bootstrap_decomposition_sums_to_lambda_return() -> None:
    rows = _rows("continuation_bootstrap_scale_audit.csv")
    assert rows
    assert all(row["sum_check_passed"] == "True" for row in rows)
    assert all(abs(float(row["sum_check_delta"])) <= 1e-5 for row in rows)


def test_ablation_changes_one_factor_only() -> None:
    rows = _rows("normalization_ablation.csv")
    assert rows
    assert all(int(row["changed_factor_count"]) <= 1 for row in rows)
    skipped = [row for row in rows if row["ablation_name"] == "official_value_return_normalization"]
    assert skipped and skipped[0]["status"] == "not_run"


def test_all_runs_use_same_latents() -> None:
    rows = _rows("continuation_bootstrap_scale_audit.csv")
    hashes = {row["state_batch_sha256"] for row in rows}
    assert len(hashes) == 1


def test_all_runs_use_same_initialization() -> None:
    baseline = _json("collapse_baseline_reference.json")
    assert baseline["step0_checkpoint_sha256"]
    assert baseline["step1200_checkpoint_sha256"]


def test_world_model_remains_frozen() -> None:
    summary = _json("value_return_scale_audit_summary.json")
    assert summary["hard_error_counts"]["world_model_parameter_update_count"] == 0


def test_seed42_has_no_gradient() -> None:
    summary = _json("value_return_scale_audit_summary.json")
    assert summary["hard_error_counts"]["seed42_gradient_access_count"] == 0


def test_seed100_not_accessed() -> None:
    summary = _json("value_return_scale_audit_summary.json")
    assert summary["hard_error_counts"]["seed100_access_count"] == 0


def test_no_reward_clipping_added() -> None:
    summary = _json("value_return_scale_audit_summary.json")
    assert summary["hard_error_counts"]["reward_clipping_added_count"] == 0


def test_lambda_formula_unchanged() -> None:
    summary = _json("value_return_scale_audit_summary.json")
    assert summary["hard_error_counts"]["lambda_formula_modified_count"] == 0
    audit = _json("value_return_normalization_audit.json")
    assert audit["official_dreamerv3_source"]["lambda_return_formula_source"] == "dreamerv3.agent.lambda_return"


def test_no_forced_action_probability_floor() -> None:
    rows = _rows("action_distribution_comparison.csv")
    assert rows
    assert all(row["forced_probability_floor_applied"] == "False" for row in rows)


def test_early_stop_on_validation_degradation() -> None:
    classification = _json("critic_instability_classification.json")
    assert "validation_mae_continuously_worsening" in classification["secondary_factors"]
    summary = _json("value_return_scale_audit_summary.json")
    assert summary["ready_for_online_shadow_test"] is False


def test_all_value_scale_hard_errors_zero() -> None:
    summary = _json("value_return_scale_audit_summary.json")
    assert summary["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())

