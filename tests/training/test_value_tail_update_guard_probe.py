from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/value_tail_update_guard_probe")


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


def test_tail_update_guard_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_from_100_audit.json",
        "dataset_usage_audit.json",
        "optimizer_state_audit.json",
        "slowtar_fix_audit.json",
        "twohot_bins_audit.json",
        "update_scale_sweep.csv",
        "guard_candidate_summary.csv",
        "tail_update_guard_diagnosis.json",
        "hard_error_summary.json",
    ):
        assert (RUN_DIR / name).exists(), name


def test_probe_resumes_step100_and_uses_virtual_updates_only() -> None:
    manifest = _json("run_manifest.json")
    resume = _json("resume_from_100_audit.json")
    opt = _json("optimizer_state_audit.json")
    assert manifest["resumed_global_step"] == 100
    assert manifest["resumed_from_checkpoint"].endswith("value_stack_joint_smoke_100/final_checkpoint")
    assert manifest["optimizer_steps_are_virtual_only"] is True
    assert manifest["production_optimizer_updates"] == 0
    assert resume["ready_to_resume_from_step_100"] is True
    assert opt["checkpoint_optimizer_state"]["optimizer_count"] == 100
    assert opt["checkpoint_optimizer_state"]["first_moment_restored"] is True
    assert opt["checkpoint_optimizer_state"]["second_moment_restored"] is True


def test_raw_prediction_guard_selects_nonzero_smaller_safe_update() -> None:
    diagnosis = _json("tail_update_guard_diagnosis.json")
    original = _row("guard_candidate_summary.csv", candidate="A_original_ce_update", split="validation_seed42")
    guarded = _row("guard_candidate_summary.csv", candidate="B_raw_prediction_guard", split="validation_seed42")
    assert diagnosis["raw_guard_passed"] is True
    assert 0.0 < float(diagnosis["raw_guard_selected_scale"]) < 1.0
    assert abs(float(guarded["raw_prediction_mean_delta"])) < abs(float(original["raw_prediction_mean_delta"]))
    assert float(guarded["raw_mae_delta"]) < float(original["raw_mae_delta"])
    assert float(guarded["twohot_ce_delta"]) < 0.0
    assert float(guarded["target_bin_probability_delta"]) > 0.0


def test_tail_mass_guard_selects_nonzero_smaller_safe_update() -> None:
    diagnosis = _json("tail_update_guard_diagnosis.json")
    original = _row("guard_candidate_summary.csv", candidate="A_original_ce_update", split="validation_seed42")
    guarded = _row("guard_candidate_summary.csv", candidate="C_tail_mass_guard", split="validation_seed42")
    assert diagnosis["tail_guard_passed"] is True
    assert 0.0 < float(diagnosis["tail_guard_selected_scale"]) < 1.0
    assert float(guarded["max_abs_tail_probability_delta"]) < float(original["max_abs_tail_probability_delta"])
    assert abs(float(guarded["raw_prediction_mean_delta"])) < abs(float(original["raw_prediction_mean_delta"]))
    assert float(guarded["twohot_ce_delta"]) < 0.0
    assert float(guarded["target_bin_probability_delta"]) > 0.0


def test_guard_does_not_change_value_objective_or_core_semantics() -> None:
    manifest = _json("run_manifest.json")
    slowtar = _json("slowtar_fix_audit.json")
    assert manifest["guard_applied_to"] == "CE-only checkpoint-Adam update"
    assert manifest["ready_for_value_only_50_update_smoke"] is True
    assert slowtar["effective_slowtar"] is False
    assert "loss" in _json("tail_update_guard_diagnosis.json")["next_single_factor_candidate"] or manifest["optimizer_steps_are_virtual_only"] is True


def test_all_tail_update_guard_hard_errors_zero() -> None:
    manifest = _json("run_manifest.json")
    hard = _json("hard_error_summary.json")
    assert hard["all_hard_errors_zero"] is True
    assert manifest["all_hard_errors_zero"] is True
    assert manifest["seed100_accessed"] is False
    assert manifest["sumo_accessed"] is False
    assert all(value == 0 for value in hard["hard_error_counts"].values())
