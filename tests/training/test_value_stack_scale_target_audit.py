from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/value_stack_scale_target_audit")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_scale_target_audit_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "official_value_pipeline_audit.json",
        "vehicle_value_pipeline_audit.json",
        "official_vs_vehicle_value_pipeline.csv",
        "normalization_state_cross_audit.json",
        "checkpoint_state_audit.json",
        "fixed_batch_value_scale_audit.csv",
        "normalization_state_values.csv",
        "value_objective_decomposition.csv",
        "bootstrap_link_audit.csv",
        "stop_gradient_audit.json",
        "selected_fix_plan.json",
        "hard_error_summary.json",
    ):
        assert (RUN_DIR / name).exists(), name


def test_scale_target_audit_uses_step100_without_updates() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["resumed_global_step"] == 100
    assert manifest["resumed_from_checkpoint"].endswith("value_stack_joint_smoke_100/final_checkpoint")
    assert manifest["optimizer_updates"] == 0
    assert manifest["seed100_access_count"] == 0 if "seed100_access_count" in manifest else True
    assert manifest["all_hard_errors_zero"] is True


def test_official_vehicle_slowtar_difference_recorded() -> None:
    manifest = _json("run_manifest.json")
    rows = _rows("official_vs_vehicle_value_pipeline.csv")
    bootstrap = [row for row in rows if row["module"] == "imagination bootstrap target"][0]
    assert manifest["official_imag_loss_slowtar_default"] is False
    assert manifest["vehicle_config_slowtar"] is True
    assert manifest["vehicle_differs_from_official_default"] is True
    assert bootstrap["compatible"] == "False"
    assert "slowtar=false" in bootstrap["official"]
    assert "slowtar=True" in bootstrap["vehicle"]


def test_online_and_slow_share_bins_recovery_and_norm_state() -> None:
    manifest = _json("run_manifest.json")
    norm = _json("normalization_state_cross_audit.json")
    assert manifest["online_and_slow_same_bins"] is True
    assert manifest["online_and_slow_same_raw_recovery"] is True
    assert manifest["online_and_slow_same_normalization_state"] is True
    assert manifest["slow_value_has_independent_normalization_state"] is False
    assert norm["online_value_state"] == "valnorm"
    assert norm["slow_value_state"] == "same valnorm"
    assert norm["bootstrap_target_state"] == "same valnorm after two-hot expected value"


def test_bootstrap_value_and_critic_target_scales_recorded() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["bootstrap_value_scale"] == "raw_value_after_twohot_decode_and_valnorm_recovery"
    assert manifest["lambda_return_value_scale"] == "raw"
    assert manifest["critic_supervision_target_scale"] == "valnorm_normalized_raw_lambda_return_twohot_distribution"


def test_online_bootstrap_has_lower_fixed_batch_raw_mae() -> None:
    manifest = _json("run_manifest.json")
    plan = _json("selected_fix_plan.json")
    assert manifest["online_bootstrap_improves_fixed_batch_mae"] is True
    assert float(manifest["online_bootstrap_validation_raw_mae"]) < float(manifest["slow_bootstrap_validation_raw_mae"])
    assert float(plan["validation_raw_mae_online_bootstrap"]) < float(plan["validation_raw_mae_slow_bootstrap"])
    assert plan["single_factor_fix_candidate"] == "set value_stack.slowtar=false for Vehicle imagination Actor-Critic path"


def test_no_parameters_or_norm_state_updated() -> None:
    hard = _json("hard_error_summary.json")["hard_error_counts"]
    assert hard["world_model_parameter_update_count"] == 0
    assert hard["tactical_actor_update_count"] == 0
    assert hard["motion_actor_update_count"] == 0
    assert hard["value_stack_update_count"] == 0
    assert hard["normalization_update_count"] == 0
    assert hard["actor_optimizer_step_count"] == 0
    assert hard["value_optimizer_step_count"] == 0
    assert hard["validation_normalization_update_count"] == 0


def test_stop_gradient_audit_records_detach_points() -> None:
    audit = _json("stop_gradient_audit.json")
    assert "stop_gradient" in audit["value_loss_target_transformed"]
    assert "stop_gradient" in audit["slow_regularization_target"]
    assert audit["normalization_state_gradient"].startswith("state updated outside")


def test_all_scale_target_hard_errors_zero() -> None:
    summary = _json("hard_error_summary.json")
    assert summary["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())
