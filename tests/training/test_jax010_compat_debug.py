from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPAT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "integration" / "jax_010_compat"
DEBUG_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "integration" / "official_debug_jax010"


def test_jit_wrapper_uses_keyword_arguments() -> None:
    transform = (PROJECT_ROOT / "third_party" / "dreamerv3" / "embodied" / "jax" / "transform.py").read_text(encoding="utf-8")
    internal = (PROJECT_ROOT / "third_party" / "dreamerv3" / "embodied" / "jax" / "internal.py").read_text(encoding="utf-8")
    agent = (PROJECT_ROOT / "third_party" / "dreamerv3" / "embodied" / "jax" / "agent.py").read_text(encoding="utf-8")
    assert "jax.jit(fn, arg_shardings, params_sharding" not in transform
    assert "jax.jit(fn, in_shardings, out_shardings" not in transform
    assert "jax.jit(lambda x: x, (original,), mirrored)" not in internal
    assert "in_shardings=internal.local_sharding" in agent


def test_jit_wrapper_preserves_input_sharding() -> None:
    changes = _json(COMPAT_DIR / "compatibility_changes.json")
    assert all("preserves" in item["semantic_equivalence"] for item in changes["changes"])
    assert any("in_shardings=arg_shardings" in item["new_api"] for item in changes["changes"])
    assert changes["jax_downgraded"] is False


def test_jit_wrapper_preserves_output_sharding() -> None:
    changes = _json(COMPAT_DIR / "compatibility_changes.json")
    assert any("out_shardings=params_sharding" in item["new_api"] for item in changes["changes"])
    assert any("out_shardings=out_shardings" in item["new_api"] for item in changes["changes"])
    assert changes["world_model_loss_changed"] is False


def test_dreamer_initializes_on_gpu() -> None:
    status = _status()
    assert status["level1_status"] == "passed"
    assert status["level2_status"] == "passed"
    assert status["actual_jax_backend"] == "gpu"
    assert status["actual_device"] == ["cuda:0"]


def test_dummy_replay_collects_sequences() -> None:
    counts = _json(DEBUG_DIR / "update_counts.json")
    assert counts["replay_size"] > 0


def test_world_model_parameters_update() -> None:
    status = _status()
    assert status["world_model_updated"] is True
    assert status["world_model_update_count"] > 0


def test_policy_parameters_update() -> None:
    status = _status()
    assert status["policy_updated"] is True
    assert status["actor_update_count"] > 0


def test_value_parameters_update() -> None:
    status = _status()
    assert status["value_updated"] is True
    assert status["value_update_count"] > 0


def test_debug_losses_are_finite() -> None:
    losses = _json(DEBUG_DIR / "loss_summary.json")
    assert losses["all_loss_values_finite"] is True
    assert all(losses["loss_finiteness"].values())


def test_debug_backend_remains_gpu() -> None:
    env = _json(DEBUG_DIR / "environment.json")
    assert env["actual_jax_backend"] == "gpu"
    assert env["actual_device"] == ["cuda:0"]


def test_checkpoint_restores_optimizer() -> None:
    restore = _json(DEBUG_DIR / "restore_audit.json")
    assert restore["restored_optimizer_state"] is True


def test_checkpoint_restores_global_step() -> None:
    restore = _json(DEBUG_DIR / "restore_audit.json")
    assert restore["restored_global_step"] >= 1000
    assert restore["global_step_after_resume"] >= 1200


def test_resume_step_is_continuous() -> None:
    restore = _json(DEBUG_DIR / "restore_audit.json")
    assert restore["global_step_continuous_after_restore"] is True


def test_patch_does_not_modify_algorithm_modules() -> None:
    changes = _json(COMPAT_DIR / "compatibility_changes.json")
    assert set(changes["changed_files"]) == {
        "embodied/jax/agent.py",
        "embodied/jax/internal.py",
        "embodied/jax/transform.py",
    }
    assert changes["rssm_math_changed"] is False
    assert changes["actor_critic_lambda_return_changed"] is False
    assert changes["replay_v2_modified"] is False


def test_libsumo_still_importable() -> None:
    baseline = _json(COMPAT_DIR / "compatibility_baseline.json")
    assert baseline["libsumo"]["importable"] is True
    assert baseline["libsumo"]["version"] == "1.27.1"


def test_post_patch_inventory_has_no_remaining_positional_jit_fix() -> None:
    inventory = _json(COMPAT_DIR / "jax_api_inventory_post_patch.json")
    assert inventory["needs_fix_count"] == 0
    assert inventory["semantic_change_count"] == 0


def _status() -> dict:
    return _json(DEBUG_DIR / "official_debug_status.json")


def _json(path: Path) -> dict:
    assert path.exists(), f"Missing expected audit file: {path}"
    return json.loads(path.read_text(encoding="utf-8"))
