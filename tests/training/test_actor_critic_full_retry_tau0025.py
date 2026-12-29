from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/actor_critic_full_retry_tau0025")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_retry_outputs_exist() -> None:
    assert (RUN_DIR / "retry_summary.json").exists()
    assert (RUN_DIR / "RETRY_TAU0025_REPORT.md").exists()
    assert (RUN_DIR / "retry_tau0025_config.yaml").exists()
    assert (RUN_DIR / "supervision" / "supervision_summary.json").exists()


def test_retry_config_matches_guarded_tau0025() -> None:
    cfg = yaml.safe_load((RUN_DIR / "retry_tau0025_config.yaml").read_text(encoding="utf-8"))
    stage = cfg["stages"]["actor_critic_full_offline"]
    assert stage["imagination_horizon"] == 5
    assert stage["critic_learning_rate"] == 7.5e-06
    assert stage["target_value_update"]["tau"] == 0.0025
    assert stage["motion_entropy_scale"] == 0.1
    assert stage["discount"] == 0.997
    assert stage["lambda"] == 0.95
    assert stage["world_model_training_enabled"] is False
    assert stage["validation"]["seed100_access_allowed"] is False


def test_retry_smoke_passed_before_full_run() -> None:
    summary = _json("retry_summary.json")
    assert summary["smoke_passed"] is True
    assert summary["smoke_updates"] == 200
    assert (RUN_DIR / "smoke_200" / "run_manifest.json").exists()


def test_retry_does_not_run_beyond_3000() -> None:
    summary = _json("retry_summary.json")
    assert summary["requested_updates"] == 3000
    assert summary["actual_updates"] <= 3000


def test_retry_records_early_stop_reason_when_triggered() -> None:
    summary = _json("retry_summary.json")
    if summary["stopped_early"]:
        assert summary["stop_reason"]
        assert summary["actual_updates"] < summary["requested_updates"]


def test_retry_critic_rows_include_target_distance() -> None:
    rows = _rows("critic_training.csv")
    assert rows
    assert "online_target_critic_distance" in rows[0]
    assert "target_update_norm" in rows[0]
    train_rows = [row for row in rows if row["split"] == "actor_critic_train"]
    assert any(float(row["target_update_norm"]) > 0.0 for row in train_rows)
    assert all(float(row["online_target_critic_distance"]) >= 0.0 for row in rows if row["online_target_critic_distance"])


def test_retry_supervision_intervals() -> None:
    checks = list(csv.DictReader((RUN_DIR / "supervision" / "supervision_100_update_checks.csv").open("r", encoding="utf-8")))
    deep = list(csv.DictReader((RUN_DIR / "supervision" / "supervision_500_update_diagnostics.csv").open("r", encoding="utf-8")))
    assert checks
    assert deep
    assert all(int(row["step"]) % 100 == 0 for row in checks)
    assert all(int(row["step"]) % 500 == 0 for row in deep)


def test_retry_hard_errors_zero() -> None:
    summary = _json("retry_summary.json")
    assert summary["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())


def test_retry_world_model_frozen_and_seed100_blocked() -> None:
    summary = _json("retry_summary.json")
    assert summary["world_model_parameter_update_count"] == 0
    assert summary["seed100_accessed"] is False


def test_retry_checkpoint_restore_recorded() -> None:
    summary = _json("retry_summary.json")
    restore = summary["checkpoint_restore"]
    assert restore["checkpoint_roundtrip_executed"] is True
    assert restore["restored_both_actors"] is True
    assert restore["restored_critic"] is True
    assert restore["world_model_still_frozen"] is True


def test_retry_best_safe_checkpoint_exists_but_ready_flag_controls_next_stage() -> None:
    summary = _json("retry_summary.json")
    assert summary["best_safe_checkpoint_exists"] is True
    if summary["stopped_early"]:
        assert summary["ready_for_sumo_short_online_policy_smoke_test"] is False

