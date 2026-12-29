from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/actor_collapse_diagnosis")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _after_distribution() -> dict[str, str]:
    return next(row for row in _rows("action_distribution_before_after.csv") if row["phase"] == "after")


def test_stop_not_mapped_to_sumo_wait() -> None:
    audit = _json("stop_transition_semantics_audit.json")
    assert audit["stop_mapped_to_sumo_wait"] is False
    assert audit["stop_actual_control_mode"] == "RULE_ENTER"


def test_stop_accumulates_time_cost() -> None:
    audit = _json("stop_transition_semantics_audit.json")
    rows = _rows("counterfactual_action_returns.csv")
    stop = next(row for row in rows if row["motion_action"] == "STOP")
    assert audit["stop_time_cost_present"] is True
    assert float(stop["time_cost_proxy"]) < 0.0


def test_stop_does_not_receive_false_progress() -> None:
    audit = _json("stop_transition_semantics_audit.json")
    assert audit["stop_receives_false_progress"] is False
    assert audit["distance_to_exit_delta_h1_mean"] <= 0.0


def test_grant_expiry_affects_continuation() -> None:
    audit = _json("continuation_audit.json")
    assert audit["grant_expiry_represented_in_start_observation"] is True
    assert audit["training_uses_probability_not_raw_logit"] is True


def test_continuation_probability_in_unit_interval() -> None:
    audit = _json("continuation_audit.json")
    assert 0.0 <= audit["min_continuation_probability"] <= 1.0
    assert 0.0 <= audit["max_continuation_probability"] <= 1.0
    assert audit["out_of_range_count"] == 0


def test_lambda_return_uses_probability_not_logit() -> None:
    audit = _json("continuation_audit.json")
    summary = _json("diagnosis_summary.json")
    assert audit["probability_not_logit"] is True
    assert audit["discount_multiplied_once_with_continuation"] is True
    assert summary["hard_error_counts"]["lambda_return_logit_usage_count"] == 0


def test_all_motion_actions_available_when_expected() -> None:
    rows = _rows("motion_action_mask_distribution.csv")
    assert any(row["mask_combo"] == "ACCELERATE+KEEP+DECELERATE+STOP" for row in rows)
    total = sum(int(row["state_count"]) for row in rows)
    full = sum(int(row["state_count"]) for row in rows if int(row["legal_action_count"]) == 4)
    assert full == total


def test_motion_mask_not_default_stop_only() -> None:
    rows = _rows("motion_action_mask_distribution.csv")
    assert not any(row["mask_combo"] == "STOP" and int(row["legal_action_count"]) == 1 for row in rows)
    assert _json("diagnosis_summary.json")["hard_error_counts"]["motion_mask_default_stop_only_count"] == 0


def test_counterfactual_returns_use_same_latent_states() -> None:
    rows = _rows("counterfactual_action_returns.csv")
    hashes = {row["state_batch_sha256"] for row in rows}
    assert len(rows) == 4
    assert len(hashes) == 1


def test_actor_gradient_attribution_sums_correctly() -> None:
    for row in _rows("motion_gradient_attribution.csv"):
        assert abs(float(row["sum_check_delta"])) < 1e-9


def test_world_model_remains_frozen() -> None:
    summary = _json("diagnosis_summary.json")
    selected = _json("selected_fix.json")
    assert summary["hard_error_counts"]["world_model_parameter_update_count"] == 0
    assert selected["world_model_modified"] is False


def test_ablation_changes_one_factor_only() -> None:
    selected = _json("selected_fix.json")
    assert selected["one_factor_only"] is True
    assert selected["factor_changed"] == "motion_entropy_scale"
    assert float(selected["new_value"]) == 0.1


def test_seed100_not_accessed() -> None:
    summary = _json("diagnosis_summary.json")
    selected = _json("selected_fix.json")
    assert summary["hard_error_counts"]["seed100_access_count"] == 0
    assert selected["runs"]["selected_fix_2000"]["seed100_accessed"] is False


def test_no_forced_action_probability_floor() -> None:
    selected = _json("selected_fix.json")
    assert selected["forced_action_probability_floor"] is False


def test_retrained_motion_actor_not_near_collapsed() -> None:
    summary = _json("diagnosis_summary.json")
    after = _after_distribution()
    assert summary["selected_fix"]["action_near_collapse_detected"] is False
    assert float(after["stop"]) < 0.9
    assert float(after["keep"]) > 0.05
    assert float(after["decelerate"]) > 0.05


def test_all_collapse_diagnosis_hard_errors_zero() -> None:
    summary = _json("diagnosis_summary.json")
    assert summary["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())
