from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTEGRATION_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "integration"


def test_training_python_is_isolated() -> None:
    boundary = _json("environment_boundary.json")
    recommended = boundary["recommended_training_environment"]
    assert recommended["conda_env_name"] == "hdv-dreamer311"
    assert recommended["python_version"] == "3.11"
    assert recommended["activation_is_not_assumed_by_code"] is True
    assert "hdv-dreamer311" in recommended["python_path"]


def test_actual_jax_device_reported() -> None:
    gpu = _json("gpu_diagnostic.json")
    assert gpu["jax"]["importable"] is True
    assert gpu["jax"].get("devices")
    assert gpu["classification"] in {
        "gpu_ready",
        "cpu_only",
        "driver_unavailable",
        "gpu_not_visible",
        "jax_not_installed",
        "jax_cuda_incompatible",
    }


def test_driver_error_not_reported_as_gpu_ready() -> None:
    gpu = _json("gpu_diagnostic.json")
    stderr = f"{gpu['nvidia_smi'].get('stdout', '')}\n{gpu['nvidia_smi'].get('stderr', '')}".lower()
    if "communicate with the nvidia driver" in stderr:
        assert gpu["classification"] == "driver_unavailable"
        assert gpu["gpu_ready"] is False


def test_official_debug_training_step() -> None:
    status = _json("official_debug_status.json")
    if status["status"] == "completed":
        assert status["world_model_updated"] is True
        assert status["policy_updated"] is True
        assert status["value_updated"] is True
        assert status["all_loss_values_finite"] is True
    else:
        assert status["status"] in {"blocked", "failed"}
        assert status.get("no_pseudo_training", True) is True


def test_official_checkpoint_roundtrip() -> None:
    status = _json("official_debug_status.json")
    if status["status"] == "completed":
        assert status["checkpoint_roundtrip_completed"] is True
        assert status["global_step_after_resume"] > status["global_step_before_resume"]
    else:
        assert status.get("checkpoint_roundtrip_completed") is False


def _json(name: str) -> dict:
    path = INTEGRATION_DIR / name
    assert path.exists(), f"Missing integration audit: {path}"
    return json.loads(path.read_text(encoding="utf-8"))
