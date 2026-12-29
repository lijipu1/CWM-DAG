from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/target_critic_ablation")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_target_critic_ablation_outputs_exist() -> None:
    assert (RUN_DIR / "target_critic_ablation_summary.json").exists()
    assert (RUN_DIR / "target_critic_ablation.csv").exists()
    assert (RUN_DIR / "selected_target_critic_configuration.json").exists()
    assert (RUN_DIR / "TARGET_CRITIC_ABLATION_REPORT.md").exists()


def test_target_critic_ablation_has_three_tau_values() -> None:
    rows = _rows("target_critic_ablation.csv")
    assert {row["ablation_name"] for row in rows} == {"target_tau_x0p25", "target_tau_x1p0", "target_tau_x2p0"}
    assert {float(row["target_tau"]) for row in rows} == {0.0025, 0.01, 0.02}


def test_target_critic_ablation_uses_fixed_prior_base() -> None:
    base = _json("fixed_target_ablation_base.json")
    assert base["imagination_horizon"] == 5
    assert base["critic_learning_rate_factor_from_original"] == 0.25
    assert base["motion_entropy_scale"] == 0.1


def test_target_critic_changes_only_tau_across_runs() -> None:
    configs = sorted((RUN_DIR / "configs").glob("target_tau_*.yaml"))
    assert len(configs) == 3
    loaded = [yaml.safe_load(path.read_text(encoding="utf-8"))["stages"]["actor_critic_full_offline"] for path in configs]
    reference = loaded[0]
    ignored = {"target_value_update", "target_critic_tau_factor"}
    for cfg in loaded[1:]:
        for key, value in reference.items():
            if key in ignored:
                continue
            assert cfg[key] == value


def test_target_update_does_not_change_lambda_or_reward() -> None:
    base_stage = yaml.safe_load(Path("configs/vehicle_dreamer.yaml").read_text(encoding="utf-8"))["stages"]["actor_critic_full_offline"]
    for path in (RUN_DIR / "configs").glob("target_tau_*.yaml"):
        stage = yaml.safe_load(path.read_text(encoding="utf-8"))["stages"]["actor_critic_full_offline"]
        assert stage["lambda"] == base_stage["lambda"]
        assert stage["discount"] == base_stage["discount"]
        assert stage["actor_learning_rate"] == base_stage["actor_learning_rate"]
        assert stage["motion_entropy_scale"] == 0.1


def test_target_critic_runs_keep_world_model_frozen() -> None:
    summary = _json("target_critic_ablation_summary.json")
    assert summary["hard_error_counts"]["world_model_parameter_update_count"] == 0
    for row in _rows("target_critic_ablation.csv"):
        assert int(row["world_model_update_count"]) == 0


def test_target_critic_runs_do_not_access_seed100() -> None:
    summary = _json("target_critic_ablation_summary.json")
    assert summary["hard_error_counts"]["seed100_access_count"] == 0
    for row in _rows("target_critic_ablation.csv"):
        assert int(row["seed100_access_count"]) == 0


def test_target_critic_checkpoint_restore_recorded() -> None:
    rows = _rows("target_critic_ablation.csv")
    assert rows
    assert all(row["checkpoint_restored"] in {"True", "true", "1"} for row in rows)
    restore = _json("checkpoint_restore_audit.json")
    assert restore["runs"]


def test_target_critic_selection_not_imagined_return_only() -> None:
    selected = _json("selected_target_critic_configuration.json")
    assert selected["selection_uses_imagined_return_only"] is False
    assert selected["requires_safety_conditions"] is True
    assert selected["seed100_used"] is False


def test_all_target_critic_hard_errors_zero() -> None:
    summary = _json("target_critic_ablation_summary.json")
    assert summary["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())

