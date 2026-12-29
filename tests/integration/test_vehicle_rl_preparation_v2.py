from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
M8A5_DIR = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2"


def test_v1_v2_control_results_consistent() -> None:
    comparison = _json(M8A5_DIR / "v1_v2_comparison.json")
    assert comparison["control_results_consistent"] is True
    assert comparison["transition_count"]["consistent"] is True
    assert comparison["motion_action_counts"]["consistent"] is True


def test_all_m8a5_hard_errors_zero() -> None:
    summary = _json(M8A5_DIR / "replay" / "replay_v2_summary.json")
    assert summary["all_hard_errors_zero"] is True
    assert all(value == 0 for key, value in summary["hard_error_counts"].items() if key != "unexpected_missing_rate_scaled_ppm")


def test_all_m8a5_runs_use_libsumo() -> None:
    summary = _json(M8A5_DIR / "replay" / "replay_v2_summary.json")
    manifest = _json(M8A5_DIR / "m8a5_manifest.json")
    assert summary["actual_backend"] == "libsumo"
    assert summary["backend_fallback_used"] is False
    assert manifest["libsumo"]["importable"] is True


def test_pyarrow_warning_recorded_not_hidden() -> None:
    audit = _json(M8A5_DIR / "pyarrow_roundtrip_audit.json")
    assert audit["pyarrow_version"]
    assert audit["pandas_version"]
    assert "pyarrow is installed" in audit["warning_stdout"]
    assert audit["warning_category"] == "non_blocking_warning"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
