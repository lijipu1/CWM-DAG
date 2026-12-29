from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/m8c_value_support_migration_audit")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _row(name: str, **match: str) -> dict[str, str]:
    for row in _rows(name):
        if all(row[key] == value for key, value in match.items()):
            return row
    raise AssertionError(f"No row in {name} matching {match}")


def test_value_support_migration_outputs_exist() -> None:
    for name in (
        "m8c_value_support_migration_audit.md",
        "support_fixed_audit.json",
        "target_encoding_compatibility.csv",
        "raw_decode_compatibility.csv",
        "checkpoint_component_binding.csv",
        "migration_scheme_comparison.csv",
        "initial_state_static_check.csv",
        "gradient_static_check.csv",
        "recommended_migration_scheme.json",
        "next_value_only_smoke_gate.md",
        "run_manifest.json",
        "hard_error_summary.json",
    ):
        assert (RUN_DIR / name).exists(), name


def test_migration_audit_does_not_train_or_access_seed100_or_sumo() -> None:
    manifest = _json("run_manifest.json")
    hard = _json("hard_error_summary.json")["hard_error_counts"]
    assert manifest["training_update_count"] == 0
    assert manifest["optimizer_update_count"] == 0
    assert manifest["seed100_accessed"] is False
    assert manifest["sumo_accessed"] is False
    assert hard["world_model_parameter_update_count"] == 0
    assert hard["actor_parameter_update_count"] == 0
    assert hard["value_stack_parameter_update_count"] == 0
    assert hard["seed100_access_count"] == 0
    assert hard["sumo_access_count"] == 0


def test_support_is_train_only_fixed_and_validation_does_not_clip() -> None:
    support = _json("support_fixed_audit.json")
    assert support["support_source"] == "train_seeds_7_13_21_lambda_return_targets_only"
    assert support["validation_used_for_support_selection"] is False
    assert support["seed100_accessed"] is False
    assert support["support_fixed_after_selection"] is True
    assert support["dynamic_support_updates_allowed"] is False
    assert support["train_target_clipping_ratio"] == 0.0
    assert support["validation_target_clipping_ratio"] == 0.0
    assert support["validation_clipping_acceptable"] is True


def test_target_encoding_reconstructs_raw_targets_under_vehicle_support() -> None:
    train = _row("target_encoding_compatibility.csv", split="train")
    val = _row("target_encoding_compatibility.csv", split="validation_seed42")
    assert float(train["reconstruction_max_abs_error"]) < 1e-5
    assert float(val["reconstruction_max_abs_error"]) < 1e-5
    assert float(train["boundary_target_ratio"]) == 0.0
    assert int(train["left_bin_min"]) > 0
    assert int(train["right_bin_max"]) < 254


def test_checkpoint_binding_requires_reinitializing_support_bound_states() -> None:
    final_layer = _row("checkpoint_component_binding.csv", component="Value Head final 255-bin logits layer")
    opt_mu = _row("checkpoint_component_binding.csv", component="Value optimizer first moment")
    opt_nu = _row("checkpoint_component_binding.csv", component="Value optimizer second moment")
    slow_final = _row("checkpoint_component_binding.csv", component="Slow Value final logits layer")
    schema = _row("checkpoint_component_binding.csv", component="checkpoint schema")
    assert final_layer["safe_to_inherit"] == "no"
    assert final_layer["required_action"] == "reinitialize"
    assert slow_final["safe_to_inherit"] == "no"
    assert opt_mu["required_action"] == "reset"
    assert opt_nu["required_action"] == "reset"
    assert schema["required_action"] == "add support metadata/hash"


def test_recommended_scheme_b_keeps_hidden_but_reinitializes_output_and_optimizer() -> None:
    rec = _json("recommended_migration_scheme.json")
    assert rec["selected_scheme"] == "B_keep_hidden_reinit_output"
    assert rec["inherit_value_hidden_layers"] is True
    assert rec["reinitialize_value_output_layer"] is True
    assert rec["initialize_slow_value_from_new_online_value"] is True
    assert rec["reset_value_optimizer_state"] is True
    assert rec["reset_normalization_state_for_clean_smoke"] is True
    assert rec["old_255bin_final_layer_load_allowed"] is False
    assert rec["ready_for_next_stage"] is True


def test_initial_static_check_has_no_raw_prediction_explosion() -> None:
    scheme_b = _row("initial_state_static_check.csv", scheme="B_keep_hidden_reinit_output")
    decode_b = _row("raw_decode_compatibility.csv", scheme="B_keep_hidden_reinit_output")
    assert abs(float(scheme_b["raw_prediction_mean"])) < 1e-4
    assert float(scheme_b["raw_prediction_std"]) == 0.0
    assert float(scheme_b["raw_mae"]) < 1.0
    assert float(scheme_b["probability_sum_max_error"]) < 1e-6
    assert scheme_b["finite"] == "True"
    assert float(decode_b["raw_expectation_sensitivity_p99"]) < 0.2


def test_scheme_c_is_not_checkpoint_safe() -> None:
    scheme_c = _row("migration_scheme_comparison.csv", scheme="C_distribution_projection_only_not_checkpoint_weights")
    assert scheme_c["scheme_is_trainable_checkpoint_candidate"] == "False"
    assert scheme_c["migration_recommendation"] == "not_checkpoint_safe"


def test_all_value_support_migration_hard_errors_zero() -> None:
    hard = _json("hard_error_summary.json")
    assert hard["all_hard_errors_zero"] is True
    assert all(value == 0 for value in hard["hard_error_counts"].values())
