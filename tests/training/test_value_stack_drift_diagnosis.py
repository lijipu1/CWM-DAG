from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/value_stack_drift_diagnosis")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_drift_diagnosis_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "checkpoint_input_audit.json",
        "step150_log_reference.json",
        "raw_transformed_alignment_by_checkpoint.csv",
        "raw_error_quantile_breakdown.csv",
        "raw_error_by_scenario_action.csv",
        "lambda_return_decomposition.csv",
        "bootstrap_growth_by_checkpoint.csv",
        "actor_value_cross_checkpoint_counterfactual.csv",
        "slow_value_bootstrap_counterfactual.csv",
        "online_slow_value_drift.csv",
        "retnorm_checkpoint_counterfactual.csv",
        "imagined_vs_replay_latent_shift.csv",
        "actor_induced_distribution_shift.json",
        "component_freeze_ablation.csv",
        "selected_diagnosis.json",
        "hard_error_summary.json",
        "bootstrap_growth.png",
        "component_freeze_ablation.png",
        "actor_value_counterfactual.png",
    ):
        assert (RUN_DIR / name).exists(), name


def test_fixed_checkpoints_and_step150_boundary() -> None:
    manifest = _json("run_manifest.json")
    audit = _json("checkpoint_input_audit.json")
    step150 = _json("step150_log_reference.json")
    assert set(manifest["source_checkpoints"].keys()) == {"100", "200", "250"}
    assert manifest["step150_model_state_available"] is False
    assert step150["step150_model_state_available"] is False
    assert step150["rows"]
    assert all(item["checkpoint_hash_matches_manifest"] is True for item in audit.values())


def test_bootstrap_growth_is_recorded() -> None:
    rows = [row for row in _rows("bootstrap_growth_by_checkpoint.csv") if row["split"] == "validation_seed42"]
    by_step = {int(row["checkpoint_step"]): row for row in rows}
    assert set(by_step) == {100, 200, 250}
    assert float(by_step[250]["bootstrap_contribution_ratio"]) > float(by_step[100]["bootstrap_contribution_ratio"])
    assert float(by_step[250]["raw_mae"]) > float(by_step[100]["raw_mae"])


def test_raw_error_quantiles_show_tail_not_hidden() -> None:
    rows = _rows("raw_error_quantile_breakdown.csv")
    assert rows
    val250 = [row for row in rows if row["checkpoint_step"] == "250" and row["split"] == "validation_seed42"]
    q50 = next(row for row in val250 if row["quantile"] == "0.5")
    q99 = next(row for row in val250 if row["quantile"] == "0.99")
    assert float(q99["raw_absolute_error"]) > float(q50["raw_absolute_error"])


def test_actor_value_cross_counterfactual_has_required_combinations() -> None:
    rows = [row for row in _rows("actor_value_cross_checkpoint_counterfactual.csv") if row["split"] == "validation_seed42"]
    labels = {row["counterfactual"] for row in rows}
    assert labels == {
        "A_step100_actor_step100_value",
        "B_step100_actor_step250_value",
        "C_step250_actor_step100_value",
        "D_step250_actor_step250_value",
    }
    by_label = {row["counterfactual"]: row for row in rows}
    assert float(by_label["D_step250_actor_step250_value"]["raw_mae"]) > float(by_label["A_step100_actor_step100_value"]["raw_mae"])
    assert float(by_label["B_step100_actor_step250_value"]["bootstrap_contribution_ratio"]) > float(by_label["A_step100_actor_step100_value"]["bootstrap_contribution_ratio"])


def test_retnorm_does_not_affect_raw_recovery() -> None:
    rows = _rows("retnorm_checkpoint_counterfactual.csv")
    assert rows
    assert all(row["retnorm_affects_value_target_or_raw_recovery"] == "False" for row in rows)
    groups: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        groups.setdefault((row["checkpoint_step"], row["split"]), set()).add(row["raw_mae"])
    assert all(len(values) == 1 for values in groups.values())


def test_component_freeze_ablations_are_single_factor_and_capped() -> None:
    rows = _rows("component_freeze_ablation.csv")
    assert rows
    assert max(int(row["local_update"]) for row in rows) == 50
    assert {row["ablation"] for row in rows} == {
        "A_freeze_actor_train_value",
        "B_train_actor_freeze_value",
        "C_freeze_tactical_train_motion_value",
        "D_freeze_motion_train_tactical_value",
    }
    assert all(row["validation_normalization_updated"] == "False" for row in rows if row["split"] == "validation_seed42")
    for name in {row["ablation"] for row in rows}:
        values = sorted({int(row["local_update"]) for row in rows if row["ablation"] == name})
        assert values == [0, 10, 20, 30, 40, 50]


def test_selected_single_factor_fix() -> None:
    selected = _json("selected_diagnosis.json")
    assert selected["most_stable_component_freeze_ablation"] == "D_freeze_motion_train_tactical_value"
    assert selected["recommended_single_factor_fix"] == "freeze_motion_actor_only_for_next_max_250_update_validation"
    assert selected["do_not_continue_long_training"] is True


def test_seed100_world_model_and_hard_errors() -> None:
    manifest = _json("run_manifest.json")
    hard = _json("hard_error_summary.json")
    assert manifest["seed100_accessed"] is False
    assert manifest["world_model_update_count"] == 0
    assert manifest["validation_gradient_access_count"] == 0
    assert manifest["validation_normalization_update_count"] == 0
    assert hard["all_hard_errors_zero"] is True
    assert all(value == 0 for value in hard["hard_error_counts"].values())
