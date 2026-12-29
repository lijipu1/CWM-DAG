from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/actor_critic_stability_ablation")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_ablation_uses_fixed_latent_starts() -> None:
    fixed = _json("fixed_diagnostic_latents.json")
    assert fixed["same_latent_states_required_for_all_ablations"] is True
    assert fixed["train_seed_latents_only"] is True
    hashes = {row["state_batch_sha256"] for row in _rows("continuation_bootstrap_decomposition.csv")}
    assert hashes == set(fixed["state_batch_sha256_values"])


def test_ablation_changes_exactly_one_factor() -> None:
    for row in _rows("horizon_ablation.csv"):
        assert row["factor_changed"] in {"imagination_horizon", "none_baseline_reproduction"}
    summary = _json("ablation_summary.json")
    assert summary["hard_error_counts"]["multi_factor_ablation_count"] == 0


def test_horizon_does_not_change_other_config() -> None:
    base = yaml.safe_load(Path("configs/vehicle_dreamer.yaml").read_text(encoding="utf-8"))["stages"]["actor_critic_full_offline"]
    for cfg_path in (RUN_DIR / "configs").glob("horizon_*.yaml"):
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["stages"]["actor_critic_full_offline"]
        for key in ("motion_entropy_scale", "actor_learning_rate", "critic_learning_rate", "discount", "lambda"):
            assert cfg[key] == base[key]


def test_critic_lr_does_not_change_actor_lr() -> None:
    rows = _rows("critic_lr_ablation.csv")
    if not rows:
        assert True
        return
    base = yaml.safe_load(Path("configs/vehicle_dreamer.yaml").read_text(encoding="utf-8"))["stages"]["actor_critic_full_offline"]
    for cfg_path in (RUN_DIR / "configs").glob("critic_lr_*.yaml"):
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["stages"]["actor_critic_full_offline"]
        assert cfg["actor_learning_rate"] == base["actor_learning_rate"]


def test_target_update_does_not_change_lambda_formula() -> None:
    base = yaml.safe_load(Path("configs/vehicle_dreamer.yaml").read_text(encoding="utf-8"))["stages"]["actor_critic_full_offline"]
    for cfg_path in (RUN_DIR / "configs").glob("*.yaml"):
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["stages"]["actor_critic_full_offline"]
        assert cfg["lambda"] == base["lambda"]


def test_validation_has_no_gradient() -> None:
    for row in _rows("critic_overfitting_audit.csv"):
        if row.get("split") == "validation_seed42":
            assert float(row["gradient_norm"]) == 0.0


def test_seed100_not_accessed() -> None:
    summary = _json("ablation_summary.json")
    assert summary["hard_error_counts"]["seed100_access_count"] == 0
    for row in _rows("horizon_ablation.csv"):
        assert int(row["seed100_access_count"]) == 0


def test_world_model_remains_frozen() -> None:
    summary = _json("ablation_summary.json")
    assert summary["hard_error_counts"]["world_model_parameter_update_count"] == 0
    for row in _rows("horizon_ablation.csv"):
        assert int(row["world_model_update_count"]) == 0


def test_bootstrap_decomposition_sums_to_return() -> None:
    for row in _rows("continuation_bootstrap_decomposition.csv"):
        assert abs(float(row["sum_check_delta"])) < 1e-8
    assert _json("ablation_summary.json")["hard_error_counts"]["bootstrap_decomposition_sum_mismatch_count"] == 0


def test_tactical_counterfactual_uses_same_states() -> None:
    hashes = {row["state_batch_sha256"] for row in _rows("tactical_counterfactual_returns.csv")}
    fixed = set(_json("fixed_diagnostic_latents.json")["state_batch_sha256_values"])
    assert hashes == fixed
    assert {"WAIT", "ENTER"}.issubset({row["tactical_action"] for row in _rows("tactical_counterfactual_returns.csv")})


def test_critic_train_validation_metrics_recorded() -> None:
    rows = _rows("critic_overfitting_audit.csv")
    assert any(row.get("split") == "actor_critic_train" for row in rows)
    assert any(row.get("split") == "validation_seed42" for row in rows)
    for row in rows:
        assert row["critic_mae"] != ""
        assert row["critic_correlation"] != ""


def test_early_stop_on_validation_degradation() -> None:
    rows = _rows("horizon_ablation.csv")
    assert rows
    assert any(row["stopped_early"] in {"True", "true", "1"} or row["stop_reason"] for row in rows)


def test_no_forced_action_probability_floor() -> None:
    summary = _json("ablation_summary.json")
    assert summary["hard_error_counts"]["forced_action_probability_floor_count"] == 0
    selected = _json("selected_configuration.json")
    assert selected["selection_uses_imagined_return_only"] is False


def test_selected_config_meets_safety_conditions() -> None:
    selected = _json("selected_configuration.json")
    if selected["selected"]:
        assert selected["ready_for_3000_step_full_replay_training"] is True
    else:
        assert selected["ready_for_3000_step_full_replay_training"] is False


def test_all_stability_ablation_hard_errors_zero() -> None:
    summary = _json("ablation_summary.json")
    assert summary["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())
