from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/value_stack_stage_a_rerun")
SMOKE_DIR = Path("outputs/vehicle_dreamer/value_stack_smoke")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_stage_a_rerun_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "initialization_audit.json",
        "value_only_20_updates.csv",
        "raw_value_statistics.csv",
        "transformed_value_statistics.csv",
        "value_bin_support_audit.csv",
        "normalization_state_history.csv",
        "slow_value_history.csv",
        "checkpoint_manifest.json",
        "checkpoint_restore_audit.json",
        "parameter_update_audit.json",
        "hard_error_summary.json",
        "raw_mae_curves.png",
        "transformed_loss_curves.png",
        "value_distribution.png",
        "normalization_scale.png",
    ):
        assert (RUN_DIR / name).exists(), name


def test_stage_a_rerun_does_not_overwrite_failed_smoke() -> None:
    manifest = _json("run_manifest.json")
    old = json.loads((SMOKE_DIR / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_value_stack_smoke_not_overwritten"] is True
    assert old["stage"] == "M8C-3.1_value_stack_smoke"
    assert old["stage_a_value_only_passed"] is False


def test_outscale_zero_is_effective() -> None:
    init = _json("initialization_audit.json")
    rows = _rows("raw_value_statistics.csv")
    train0 = next(row for row in rows if row["split"] == "train" and row["step"] == "0")
    val0 = next(row for row in rows if row["split"] == "validation_seed42" and row["step"] == "0")
    assert init["fresh_initialization"] is True
    assert init["loaded_value_checkpoint"] is False
    assert init["value_head_outscale"] == 0.0
    assert init["outscale_zero_effective"] is True
    assert float(train0["raw_prediction_std"]) == 0.0
    assert float(val0["raw_prediction_std"]) == 0.0
    assert float(train0["raw_prediction_mean"]) == 0.0


def test_stage_a_runs_exactly_twenty_value_updates_only() -> None:
    manifest = _json("run_manifest.json")
    rows = _rows("value_only_20_updates.csv")
    assert manifest["updates_executed"] == 20
    assert manifest["stopped_early"] is False
    assert sorted({int(row["step"]) for row in rows}) == [0, 1, 5, 10, 15, 20]
    assert {row["split"] for row in rows} == {"train", "validation_seed42"}
    assert not (RUN_DIR / "value_stack_training.csv").exists()


def test_raw_mae_reasonable_and_stable() -> None:
    rows = _rows("raw_value_statistics.csv")
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "validation_seed42"]
    assert max(float(row["raw_mae"]) for row in rows) < 10.0
    assert float(train[-1]["raw_mae"]) <= float(train[0]["raw_mae"]) * 1.02
    assert float(val[-1]["raw_mae"]) <= float(val[0]["raw_mae"]) * 1.02


def test_transformed_loss_decreases_without_explosion() -> None:
    rows = _rows("transformed_value_statistics.csv")
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "validation_seed42"]
    assert float(train[-1]["transformed_loss"]) < float(train[0]["transformed_loss"])
    assert float(val[-1]["transformed_loss"]) < float(val[0]["transformed_loss"])
    assert max(float(row["transformed_loss"]) for row in rows) < 20.0


def test_value_bins_do_not_saturate_and_probabilities_are_valid() -> None:
    rows = _rows("value_bin_support_audit.csv")
    assert rows
    assert all(row["edge_saturation_detected"] == "False" for row in rows)
    assert all(row["invalid_value_distribution"] == "False" for row in rows)
    assert max(abs(float(row["probability_sum_error"])) for row in rows) < 1e-5
    assert max(float(row["target_edge_bin_ratio"]) for row in rows) == 0.0
    assert max(float(row["prediction_edge_probability"]) for row in rows) < 0.01


def test_normalization_and_slow_value_are_stable() -> None:
    norm_rows = _rows("normalization_state_history.csv")
    slow_rows = _rows("slow_value_history.csv")
    assert norm_rows and slow_rows
    assert all(row["validation_updated_normalization"] == "False" for row in norm_rows if row["split"] == "validation_seed42")
    assert all(float(row["retnorm_scale"]) > 0.0 for row in norm_rows)
    assert max(float(row["retnorm_scale"]) for row in norm_rows) == 1.0
    assert max(abs(float(row["online_slow_value_mean_distance"])) for row in slow_rows) < 0.01


def test_world_model_and_actors_are_frozen_in_stage_a() -> None:
    manifest = _json("run_manifest.json")
    init = _json("initialization_audit.json")
    audit = _json("parameter_update_audit.json")
    assert init["actors_frozen"] is True
    assert manifest["world_model_update_count"] == 0
    assert manifest["world_model_parameter_update_norm"] == 0.0
    assert manifest["tactical_actor_parameter_update_norm"] == 0.0
    assert manifest["motion_actor_parameter_update_norm"] == 0.0
    assert audit["tactical_actor_parameter_update_norm"] == 0.0
    assert audit["motion_actor_parameter_update_norm"] == 0.0
    assert manifest["seed100_accessed"] is False
    assert manifest["backend"] == "gpu"


def test_stage_a_checkpoint_restores_value_stack() -> None:
    restore = _json("checkpoint_restore_audit.json")
    assert restore["checkpoint_roundtrip_executed"] is True
    assert restore["value_stack_params_restored"] is True
    assert restore["normalization_state_restored"] is True
    assert restore["raw_value_output_restored"] is True
    assert restore["legacy_raw_critic_checkpoint_loaded"] is False


def test_stage_a_ready_for_joint_smoke() -> None:
    manifest = _json("run_manifest.json")
    assert manifest["ready_for_100_update_joint_smoke"] is True


def test_all_stage_a_rerun_hard_errors_zero() -> None:
    summary = _json("hard_error_summary.json")
    manifest = _json("run_manifest.json")
    assert summary["all_hard_errors_zero"] is True
    assert manifest["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())
