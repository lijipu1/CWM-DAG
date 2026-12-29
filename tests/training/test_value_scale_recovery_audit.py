from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/value_scale_recovery_audit")
SMOKE_DIR = Path("outputs/vehicle_dreamer/value_stack_smoke")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_value_scale_recovery_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "official_value_transform_order.json",
        "vehicle_value_transform_order.json",
        "official_vs_vehicle_transform_order.csv",
        "deterministic_value_roundtrip.csv",
        "fixed_batch_value_trace_train.csv",
        "fixed_batch_value_trace_validation.csv",
        "retnorm_recovery_comparison.csv",
        "twohot_expectation_decode_audit.json",
        "value_metric_definition_audit.json",
        "five_update_value_only_validation.csv",
        "selected_fix_plan.json",
        "hard_error_summary.json",
    ):
        assert (RUN_DIR / name).exists(), name


def test_previous_value_stack_smoke_not_overwritten() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["source_value_stack_smoke_not_overwritten"] is True
    assert SMOKE_DIR.exists()
    old_manifest = json.loads((SMOKE_DIR / "run_manifest.json").read_text(encoding="utf-8"))
    assert old_manifest["stage"] == "M8C-3.1_value_stack_smoke"
    assert old_manifest["stage_a_value_only_passed"] is False


def test_official_value_bins_are_raw_symexp_spaced() -> None:
    official = _json("official_value_transform_order.json")
    decode = _json("twohot_expectation_decode_audit.json")
    assert official["twohot_bins"]["space"] == "raw_symexp_spaced_bins"
    assert decode["bins_space"] == "raw_symexp_spaced"
    assert decode["post_expectation_symexp_used"] is False
    assert decode["uniform_zero_logit_prediction"] == 0.0


def test_vehicle_transform_order_matches_official_after_fix() -> None:
    rows = _rows("official_vs_vehicle_transform_order.csv")
    assert rows
    assert all(row["compatible_after_fix"] == "True" for row in rows)
    vehicle = _json("vehicle_value_transform_order.json")
    assert vehicle["initialization_boundary"]["current_fix"].endswith("outscale=0.0.")


def test_value_head_outscale_configured_zero() -> None:
    cfg = yaml.safe_load(Path("configs/vehicle_dreamer.yaml").read_text(encoding="utf-8"))
    assert cfg["stages"]["actor_critic_single_batch"]["value_stack"]["outscale"] == 0.0
    assert cfg["stages"]["value_stack_smoke"]["value_stack"]["outscale"] == 0.0


def test_deterministic_roundtrip_large_values() -> None:
    rows = _rows("deterministic_value_roundtrip.csv")
    assert rows
    complete = [row for row in rows if row["path"] in {"official_complete_target_encode_decode", "vehicle_complete_target_encode_decode"}]
    assert complete
    assert all(row["finite"] == "True" for row in complete)
    assert max(float(row["relative_error"]) for row in complete) < 1e-5


def test_fixed_batch_raw_metric_uses_same_scale() -> None:
    rows = _rows("fixed_batch_value_trace_validation.csv")
    assert rows
    assert all(row["same_scale_raw_metric"] == "True" for row in rows)
    assert max(float(row["raw_absolute_error"]) for row in rows) < 20.0
    assert all(row["denormalized_raw_prediction"] == row["distribution_prediction_raw_space"] for row in rows)


def test_retnorm_not_used_for_raw_recovery_when_valnorm_none() -> None:
    rows = _rows("retnorm_recovery_comparison.csv")
    assert rows
    assert all(row["diagnosis"] == "retnorm_not_used_for_raw_value_recovery_when_valnorm_impl_is_none" for row in rows)
    assert all(float(row["amplification_vs_no_retnorm"]) == 1.0 for row in rows)


def test_five_update_validation_is_capped_and_stable() -> None:
    manifest = _json("run_manifest.json")
    rows = _rows("five_update_value_only_validation.csv")
    assert manifest["updates_executed"] == 5
    assert max(int(row["step"]) for row in rows) == 5
    val = [row for row in rows if row["split"] == "validation_seed42"]
    train = [row for row in rows if row["split"] == "train"]
    assert float(val[-1]["raw_mae"]) <= float(val[0]["raw_mae"]) * 1.02
    assert float(train[-1]["raw_mae"]) <= float(train[0]["raw_mae"]) * 1.02
    assert float(train[-1]["transformed_loss"]) < float(train[0]["transformed_loss"])


def test_validation_does_not_update_norm_state_in_audit() -> None:
    rows = _rows("five_update_value_only_validation.csv")
    val = [row for row in rows if row["split"] == "validation_seed42"]
    assert val
    assert all(row["validation_updated_normalization"] == "False" for row in val)


def test_selected_fix_is_minimal_and_ready_for_stage_a() -> None:
    fix = _json("selected_fix_plan.json")
    assert fix["problem_found"] == "value_head_output_initialization_not_official_compatible"
    assert fix["minimal_fix_implemented"] is True
    assert "reward weights" in fix["not_changed"]
    assert fix["ready_to_rerun_20_update_stage_a"] is True


def test_world_model_frozen_and_seed100_not_accessed_in_value_scale_audit() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["world_model_update_count"] == 0
    assert manifest["seed100_accessed"] is False
    assert manifest["backend"] == "gpu"
    assert any("cuda" in device.lower() for device in manifest["devices"])


def test_all_value_scale_hard_errors_zero() -> None:
    summary = _json("hard_error_summary.json")
    manifest = _json("run_manifest.json")
    assert summary["all_hard_errors_zero"] is True
    assert manifest["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())
