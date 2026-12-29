from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import yaml

from src.agents.vehicle.dreamer_adapter.value_stack import (
    VALUE_STACK_SCHEMA_VERSION,
    stable_softmax,
    symexp,
    symlog,
    twohot_loss,
    twohot_pred_from_logits,
    twohot_target,
    value_bins,
)


RUN_DIR = Path("outputs/vehicle_dreamer/value_stack_single_batch")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_value_stack_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "official_module_reuse_audit.json",
        "value_stack_implementation.json",
        "value_representation_audit.json",
        "normalization_state_audit.json",
        "raw_transformed_value_comparison.csv",
        "value_distribution_statistics.csv",
        "actor_objective_scale.csv",
        "parameter_update_audit.json",
        "checkpoint_manifest.json",
        "checkpoint_restore_audit.json",
        "hard_error_summary.json",
    ):
        assert (RUN_DIR / name).exists()


def test_config_declares_value_stack_schema() -> None:
    cfg = yaml.safe_load(Path("configs/vehicle_dreamer.yaml").read_text(encoding="utf-8"))
    stack = cfg["stages"]["actor_critic_single_batch"]["value_stack"]
    assert stack["schema_version"] == VALUE_STACK_SCHEMA_VERSION
    assert stack["distribution"] == "symexp_twohot"
    assert stack["bins"] == 255


def test_symlog_inverse_roundtrip() -> None:
    values = np.asarray([-1000.0, -10.0, 0.0, 10.0, 1000.0], dtype=np.float32)
    recovered = symexp(symlog(values, np), np)
    assert np.max(np.abs(recovered - values)) < 1e-3


def test_twohot_encode_decode_and_loss_are_finite() -> None:
    bins = value_bins(np, 255)
    targets = np.asarray([-5.0, 0.0, 7.5], dtype=np.float32)
    encoded = twohot_target(targets, bins, np)
    assert encoded.shape == (3, 255)
    assert np.allclose(encoded.sum(axis=-1), 1.0)
    logits = np.zeros((3, 255), dtype=np.float32)
    decoded = twohot_pred_from_logits(logits, bins, np)
    loss = twohot_loss(logits, targets, bins, np)
    assert np.isfinite(decoded).all()
    assert np.isfinite(loss).all()


def test_value_distribution_probabilities_are_valid() -> None:
    rows = _rows("value_distribution_statistics.csv")
    assert rows
    assert all(row["invalid_value_distribution"] == "False" for row in rows)
    assert all(abs(float(row["probability_sum_error"])) <= 1e-5 for row in rows)
    probs = stable_softmax(np.zeros((2, 255), dtype=np.float32), np)
    assert np.allclose(probs.sum(axis=-1), 1.0)


def test_value_stack_reuses_official_semantics() -> None:
    audit = _json("official_module_reuse_audit.json")
    assert audit["lambda_return"] == "dreamerv3.agent.lambda_return"
    assert "TwoHot compatible" in audit["twohot_semantics"]
    assert audit["custom_normalization_algorithm_added"] is False
    assert audit["raw_scalar_mse_main_loss_removed"] is True


def test_value_head_structure_and_parameter_count() -> None:
    impl = _json("value_stack_implementation.json")
    value = impl["value_head"]
    assert value["input"] == "frozen RSSM imagined latent"
    assert value["output_bins"] == 255
    assert value["distribution"] == "symexp_twohot"
    assert int(value["parameter_count"]) > 0


def test_slow_value_and_normalization_state_declared() -> None:
    impl = _json("value_stack_implementation.json")
    assert impl["slow_value"]["method"] == "ema"
    assert impl["slow_value"]["lambda_return_uses_slow_value"] is True
    assert set(impl["normalization"]) == {"retnorm", "valnorm", "advnorm"}


def test_validation_does_not_update_normalization_state() -> None:
    audit = _json("normalization_state_audit.json")
    manifest = _json("run_manifest.json")
    assert audit["validation_normalization_update_count"] == 0
    assert audit["seed42_validation_updates_stats"] is False
    assert manifest["validation_normalization_update_count"] == 0


def test_raw_and_transformed_metrics_are_recorded() -> None:
    rows = _rows("raw_transformed_value_comparison.csv")
    assert rows
    for row in rows:
        assert np.isfinite(float(row["raw_lambda_return_mean"]))
        assert np.isfinite(float(row["transformed_lambda_return_mean"]))
        assert float(row["raw_metric_recovery_error"]) == 0.0


def test_actor_objective_uses_normalized_advantage_scale() -> None:
    rows = _rows("actor_objective_scale.csv")
    assert rows
    assert all(np.isfinite(float(row["actor_objective_scale"])) for row in rows)
    assert all(np.isfinite(float(row["return_norm_scale"])) for row in rows)
    assert all(float(row["return_norm_scale"]) >= 1.0 for row in rows)


def test_world_model_frozen_and_value_stack_updates() -> None:
    audit = _json("parameter_update_audit.json")
    manifest = _json("run_manifest.json")
    assert audit["world_model_parameter_update_count"] == 0
    assert manifest["world_model_parameter_update_count"] == 0
    assert float(audit["value_head_parameter_update_norm"]) > 0.0
    assert float(audit["tactical_actor_parameter_update_norm"]) > 0.0
    assert float(audit["motion_actor_parameter_update_norm"]) > 0.0


def test_no_raw_scalar_mse_main_loss() -> None:
    audit = _json("parameter_update_audit.json")
    assert audit["raw_scalar_critic_parameter_count"] == 0
    assert audit["raw_scalar_mse_used_as_main_loss"] is False


def test_wait_and_safety_denied_motion_gradients_zero() -> None:
    rows = _rows("actor_objective_scale.csv")
    assert rows
    assert all(float(row["wait_motion_gradient_norm"]) == 0.0 for row in rows)
    assert all(float(row["safety_denied_motion_gradient_norm"]) == 0.0 for row in rows)


def test_checkpoint_schema_and_state_payload() -> None:
    manifest = _json("checkpoint_manifest.json")
    assert manifest["schema_version"] == VALUE_STACK_SCHEMA_VERSION
    final = manifest["final_checkpoint"]
    assert final["contains_value_stack"] is True
    assert final["contains_slow_value"] is True
    assert final["contains_return_normalization_state"] is True
    assert final["contains_value_normalization_state"] is True
    assert final["contains_advantage_normalization_state"] is True
    assert manifest["legacy_raw_critic_checkpoint_accepted"] is False


def test_checkpoint_restore_preserves_value_stack_state() -> None:
    restore = _json("checkpoint_restore_audit.json")
    assert restore["checkpoint_roundtrip_executed"] is True
    assert restore["schema_version"] == VALUE_STACK_SCHEMA_VERSION
    assert restore["value_stack_params_restored"] is True
    assert restore["normalization_state_restored"] is True
    assert restore["raw_value_output_restored"] is True
    assert restore["legacy_raw_critic_checkpoint_loaded"] is False


def test_seed100_not_accessed_and_backend_gpu() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["seed100_accessed"] is False
    assert manifest["backend"] == "gpu"
    assert any("cuda" in device.lower() for device in manifest["devices"])


def test_all_value_stack_hard_errors_zero() -> None:
    summary = _json("hard_error_summary.json")
    manifest = _json("run_manifest.json")
    assert summary["all_hard_errors_zero"] is True
    assert manifest["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())
    assert manifest["ready_for_100_update_value_stack_smoke_training"] is True
