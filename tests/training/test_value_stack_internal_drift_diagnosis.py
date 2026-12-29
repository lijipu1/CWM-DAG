from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/value_stack_internal_drift_diagnosis")
VARIANTS = ("baseline", "freeze_slow_value", "online_bootstrap_reference")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_internal_drift_outputs_exist() -> None:
    assert (RUN_DIR / "run_manifest.json").exists()
    assert (RUN_DIR / "ablation_comparison.csv").exists()
    for variant in VARIANTS:
        sub = RUN_DIR / variant
        for name in (
            "run_manifest.json",
            "effective_config.yaml",
            "temporal_drift_history.csv",
            "online_value_history.csv",
            "slow_value_history.csv",
            "bootstrap_target_history.csv",
            "lambda_return_decomposition.csv",
            "raw_target_prediction_history.csv",
            "seed42_validation_history.csv",
            "lag_analysis.csv",
            "freeze_audit.json",
            "hard_error_summary.json",
            "validation_raw_mae_vs_step.png",
            "transformed_loss_vs_step.png",
            "online_slow_distance_vs_step.png",
            "bootstrap_ratio_vs_step.png",
            "online_slow_value_mean_vs_step.png",
            "raw_target_prediction_mean_vs_step.png",
            "drift_timeline.png",
        ):
            assert (sub / name).exists(), f"{variant}/{name}"


def test_each_variant_resumes_from_step100_and_runs_to_step175() -> None:
    for variant in VARIANTS:
        manifest = _json(RUN_DIR / variant / "run_manifest.json")
        assert manifest["resumed_global_step"] == 100
        assert manifest["resumed_from_checkpoint"].endswith("value_stack_joint_smoke_100/final_checkpoint")
        assert manifest["actual_final_global_step"] == 175
        assert manifest["additional_updates_completed"] == 75
        assert manifest["seed100_accessed"] is False


def test_record_steps_are_high_frequency() -> None:
    expected = [100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 175]
    for variant in VARIANTS:
        rows = _rows(RUN_DIR / variant / "seed42_validation_history.csv")
        assert [int(row["step"]) for row in rows] == expected


def test_baseline_reproduces_value_bootstrap_drift() -> None:
    manifest = _json(RUN_DIR / "baseline" / "run_manifest.json")
    assert manifest["validation_raw_mae_worsened"] is True
    assert manifest["bootstrap_ratio_increased"] is True
    assert manifest["online_slow_distance_increased"] is True
    timeline = manifest["drift_timeline"]
    assert timeline["online_value_drift"]["relative_10pct_first_step"] == 105
    assert timeline["raw_prediction_drift"]["relative_10pct_first_step"] == 105


def test_freeze_slow_value_really_freezes_slow_parameters() -> None:
    manifest = _json(RUN_DIR / "freeze_slow_value" / "run_manifest.json")
    audit = _json(RUN_DIR / "freeze_slow_value" / "freeze_audit.json")
    assert manifest["freeze_slow_value"] is True
    assert audit["slow_value_frozen"] is True
    assert float(audit["slow_value_parameter_update_norm"]) == 0.0
    assert manifest["bootstrap_ratio_increased"] is False


def test_online_bootstrap_reference_is_diagnostic_only_and_improves_mae() -> None:
    root = _json(RUN_DIR / "run_manifest.json")
    online = _json(RUN_DIR / "online_bootstrap_reference" / "run_manifest.json")
    baseline = _json(RUN_DIR / "baseline" / "run_manifest.json")
    assert online["online_as_bootstrap_reference"] is True
    assert root["online_bootstrap_reference_improved"] is True
    assert float(online["final_validation_raw_mae"]) < float(baseline["final_validation_raw_mae"])


def test_actors_and_world_model_are_frozen_for_all_variants() -> None:
    for variant in VARIANTS:
        manifest = _json(RUN_DIR / variant / "run_manifest.json")
        audit = _json(RUN_DIR / variant / "freeze_audit.json")
        assert manifest["world_model_update_count"] == 0
        assert manifest["world_model_parameter_update_norm"] == 0.0
        assert audit["tactical_actor_hash_unchanged"] is True
        assert audit["motion_actor_hash_unchanged"] is True
        assert audit["actor_optimizer_count_unchanged"] is True
        assert float(audit["tactical_actor_parameter_update_norm"]) == 0.0
        assert float(audit["motion_actor_parameter_update_norm"]) == 0.0
        assert int(audit["actor_optimizer_step_delta"]) == 0


def test_validation_and_seed_boundaries_for_all_variants() -> None:
    for variant in VARIANTS:
        manifest = _json(RUN_DIR / variant / "run_manifest.json")
        assert manifest["seed42_gradient_access_count"] == 0
        assert manifest["seed100_accessed"] is False
        norm_rows = _rows(RUN_DIR / variant / "normalization_history.csv")
        assert all(row["validation_updated_normalization"] == "False" for row in norm_rows if row["split"] == "validation_seed42")


def test_lag_analysis_and_timeline_present() -> None:
    for variant in VARIANTS:
        lag = _rows(RUN_DIR / variant / "lag_analysis.csv")
        timeline = _json(RUN_DIR / variant / "drift_timeline.json")
        assert lag
        assert "ordered_events_relative_10pct" in timeline
        assert "online_value_drift" in timeline
        assert "validation_mae_worsening" in timeline


def test_all_internal_drift_hard_errors_zero() -> None:
    root = _json(RUN_DIR / "run_manifest.json")
    assert root["all_hard_errors_zero"] is True
    for variant in VARIANTS:
        summary = _json(RUN_DIR / variant / "hard_error_summary.json")
        assert summary["all_hard_errors_zero"] is True
        assert all(value == 0 for value in summary["hard_error_counts"].values())
