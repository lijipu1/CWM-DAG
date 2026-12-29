from __future__ import annotations

import csv
import json
from pathlib import Path


D6_DIR = Path("outputs/vehicle_dreamer/m8c_d6_vehicle_support_actor_critic_100_smoke")
D7_DIR = Path("outputs/vehicle_dreamer/m8c_d7_actor_critic_500_stability")
GATE_DIR = Path("outputs/vehicle_dreamer/m8c_d6_d7_gate")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_d6_outputs_and_gate_files_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_checkpoint_audit.json",
        "optimizer_restore_audit.json",
        "actor_critic_training.csv",
        "seed42_validation_history.csv",
        "actor_probability_history.csv",
        "lambda_return_bootstrap_history.csv",
        "d6_gate.json",
        "d6_training_summary_zh.md",
        "checkpoint_restore_audit.json",
        "hard_error_summary.json",
        "final_checkpoint/checkpoint.pkl",
        "final_checkpoint/manifest.json",
    ):
        assert (D6_DIR / name).exists(), name
    for name in ("d6_gate.json", "d7_gate.json", "d6_training_summary_zh.md", "m7_final_stability_gate.md", "overall_gate.json"):
        assert (GATE_DIR / name).exists(), name


def test_d6_resumes_from_d5b_vehicle_support_checkpoint() -> None:
    manifest = _json(D6_DIR / "run_manifest.json")
    support = manifest["support_metadata"]
    assert manifest["stage"] == "M8C-D6_vehicle_specific_support_actor_critic_gate"
    assert manifest["input_checkpoint"] == "outputs/vehicle_dreamer/m8c_d5b_value_support_slow_value_ema_smoke/final_checkpoint"
    assert manifest["resumed_global_step"] == 125
    assert manifest["slowtar"] is False
    assert support["support_type"] == "vehicle_train_absmax_margin"
    assert support["support_version"] == "vehicle_support_v1_train_seeds_7_13_21"
    assert abs(support["symlog_min"] + 3.2506163120269775) < 1e-9
    assert abs(support["symlog_max"] - 3.2506163120269775) < 1e-9


def test_d6_restores_actor_and_value_optimizer_state_without_value_reinit() -> None:
    resume = _json(D6_DIR / "resume_checkpoint_audit.json")
    opt = _json(D6_DIR / "optimizer_restore_audit.json")
    assert resume["ready_to_resume"] is True
    assert resume["contains_actor_optimizer"] is True
    assert resume["contains_value_optimizer"] is True
    assert resume["actor_optimizer_count_max"] == 100
    assert resume["value_optimizer_count_max"] == 25
    assert opt["actor_optimizer_state_restored"] is True
    assert opt["value_optimizer_state_restored"] is True
    assert opt["value_optimizer_state_source"] == "input_checkpoint"
    assert opt["support_metadata_restored"] is True


def test_d6_fails_gate_on_validation_raw_mae_worsening_and_blocks_d7() -> None:
    gate = _json(GATE_DIR / "d6_gate.json")
    d7 = _json(GATE_DIR / "d7_gate.json")
    overall = _json(GATE_DIR / "overall_gate.json")
    assert gate["d6_pass"] is False
    assert gate["stopped_early"] is True
    assert gate["stop_reason"] == "validation_raw_mae_three_eval_worsening"
    assert gate["updates_completed"] == 60
    assert gate["checks"]["completed_requested_updates"] is False
    assert gate["checks"]["validation_raw_mae_stable"] is False
    assert gate["ready_for_d7"] is False
    assert d7["skipped"] is True
    assert d7["d7_pass"] is False
    assert overall["ready_for_M8_preflight"] is False


def test_d6_value_and_bootstrap_metrics_show_failure_without_tail_explosion() -> None:
    gate = _json(GATE_DIR / "d6_gate.json")
    assert gate["final_validation_raw_mae"] > gate["initial_validation_raw_mae"] * 1.10
    assert gate["final_transformed_ce"] < gate["initial_transformed_ce"]
    assert gate["final_bootstrap_ratio"] < 0.05
    assert gate["final_online_slow_distance"] < 0.25
    assert gate["final_tail_raw_contribution"] < 10.0


def test_d6_actors_do_not_collapse_before_gate_stop() -> None:
    gate = _json(GATE_DIR / "d6_gate.json")
    assert gate["checks"]["tactical_no_collapse"] is True
    assert gate["checks"]["motion_no_collapse"] is True
    assert max(gate["final_tactical_wait_probability"], gate["final_tactical_enter_probability"]) <= 0.98
    motion = (
        gate["final_motion_accelerate_probability"],
        gate["final_motion_keep_probability"],
        gate["final_motion_decelerate_probability"],
        gate["final_motion_stop_probability"],
    )
    assert max(motion) <= 0.95
    assert gate["final_tactical_entropy"] > 1e-4
    assert gate["final_motion_entropy"] > 1e-4


def test_d6_safety_and_data_boundaries_hold() -> None:
    manifest = _json(D6_DIR / "run_manifest.json")
    hard = _json(D6_DIR / "hard_error_summary.json")["hard_error_counts"]
    assert manifest["world_model_update_count"] == 0
    assert manifest["seed100_accessed"] is False
    assert manifest["sumo_accessed"] is False
    assert hard["world_model_parameter_update_count"] == 0
    assert hard["seed42_gradient_access_count"] == 0
    assert hard["seed100_access_count"] == 0
    assert hard["sumo_access_count"] == 0
    assert hard["illegal_action_count"] == 0
    assert hard["wait_motion_gradient_count"] == 0
    assert hard["safety_denied_motion_gradient_count"] == 0
    assert hard["nan_loss_count"] == 0
    assert hard["inf_loss_count"] == 0
    assert hard["cpu_fallback_count"] == 0


def test_d6_checkpoint_restore_contains_full_schema_v2_state() -> None:
    restore = _json(D6_DIR / "checkpoint_restore_audit.json")
    assert restore["schema_version"] == "vehicle_actor_critic_value_stack_v2"
    assert restore["checkpoint_hash_matches_manifest"] is True
    assert restore["support_metadata_restored"] is True
    assert restore["all_required_states_present"] is True
    assert restore["contains_tactical_actor"] is True
    assert restore["contains_motion_actor"] is True
    assert restore["contains_actor_optimizer"] is True
    assert restore["contains_value_optimizer"] is True
    assert restore["contains_rng"] is True


def test_d7_training_outputs_are_not_created_when_d6_fails() -> None:
    assert not (D7_DIR / "run_manifest.json").exists()
    assert not (D7_DIR / "final_checkpoint" / "checkpoint.pkl").exists()
    assert _json(GATE_DIR / "d7_gate.json")["reason"] == "D6 failed; D7 forbidden by gate."


def test_all_d6_hard_errors_zero_even_when_gate_fails() -> None:
    hard = _json(D6_DIR / "hard_error_summary.json")
    manifest = _json(D6_DIR / "run_manifest.json")
    assert hard["all_hard_errors_zero"] is True
    assert manifest["all_hard_errors_zero"] is True
    assert all(value == 0 for value in hard["hard_error_counts"].values())
    assert all(value == 0 for value in manifest["hard_error_counts"].values())
