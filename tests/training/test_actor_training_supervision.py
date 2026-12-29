from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/actor_training_supervision")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_supervision_outputs_exist() -> None:
    assert (RUN_DIR / "supervision_summary.json").exists()
    assert (RUN_DIR / "supervision_100_update_checks.csv").exists()
    assert (RUN_DIR / "supervision_500_update_diagnostics.csv").exists()
    assert (RUN_DIR / "SUPERVISION_REPORT.md").exists()


def test_supervision_uses_100_update_interval() -> None:
    summary = _json("supervision_summary.json")
    assert summary["regular_check_interval_updates"] == 100
    rows = _rows("supervision_100_update_checks.csv")
    assert rows
    assert all(int(row["step"]) % 100 == 0 for row in rows)


def test_deep_diagnostics_use_500_update_interval() -> None:
    summary = _json("supervision_summary.json")
    assert summary["deep_diagnostic_interval_updates"] == 500
    rows = _rows("supervision_500_update_diagnostics.csv")
    assert rows
    assert all(int(row["step"]) % 500 == 0 for row in rows)


def test_supervision_detects_critic_degradation_stop() -> None:
    summary = _json("supervision_summary.json")
    assert summary["stop_required"] is True
    assert summary["manifest_stop_reason"] == "critic_validation_mae_continuously_worsening"
    assert summary["recommendation"] != "candidate_ready_for_guarded_3000_step_retry"


def test_supervision_records_action_distribution() -> None:
    rows = _rows("supervision_100_update_checks.csv")
    latest = rows[-1]
    assert float(latest["enter_probability"]) > 0.97
    assert float(latest["stop_probability"]) > 0.5
    assert latest["decision"] == "stop"


def test_supervision_keeps_hard_errors_visible() -> None:
    summary = _json("supervision_summary.json")
    assert summary["all_hard_errors_zero"] is True
    assert summary["world_model_parameter_update_count"] == 0
    assert summary["seed100_accessed"] is False


def test_supervision_includes_ablation_result() -> None:
    summary = _json("supervision_summary.json")
    selected = summary["ablation_selected"]
    assert selected["ablation_name"] == "critic_lr_x0p25"
    assert selected["ready_for_3000_step_full_replay_training"] is False
