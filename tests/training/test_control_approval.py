from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.training.control_approval import approve_control_checkpoint


def _training_run(root: Path) -> tuple[Path, str]:
    checkpoint = root / "best_checkpoint"
    checkpoint.mkdir(parents=True)
    payload = b"reviewed-checkpoint"
    (checkpoint / "checkpoint.pkl").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    (checkpoint / "manifest.json").write_text(
        json.dumps({"checkpoint_sha256": digest, "approved_for_control": False})
    )
    (root / "run_manifest.json").write_text(
        json.dumps({"eligible_for_control_review": True, "all_hard_errors_zero": True})
    )
    return root, digest


def test_diffusion_approval_requires_independent_calibration_gate(tmp_path: Path) -> None:
    run, digest = _training_run(tmp_path / "run")
    gate = tmp_path / "calibration.json"
    guard = tmp_path / "condition_guard.npz"
    guard.write_bytes(b"reviewed-ood-guard")
    guard_digest = hashlib.sha256(guard.read_bytes()).hexdigest()
    calibrator = tmp_path / "probability_calibrator.json"
    calibrator.write_text('{"schema_version":"diffusion_probability_calibrator_v1","offset":0.0}')
    calibrator_digest = hashlib.sha256(calibrator.read_bytes()).hexdigest()
    gate.write_text(
        json.dumps(
            {
                "schema_version": "diffusion_collision_calibration_v1",
                "checkpoint_sha256": digest,
                "passed": True,
                "hard_error_count": 0,
                "seed100_access_count": 0,
                "sample_count": 500,
                "brier_score": 0.05,
                "expected_calibration_error": 0.03,
                "collision_recall": 0.98,
                "trajectory_samples": 32,
                "ood_fail_closed": True,
                "condition_guard_sha256": guard_digest,
                "calibration_fit_count": 256,
                "calibration_gate_disjoint": True,
                "probability_calibrator_sha256": calibrator_digest,
            }
        )
    )
    approved = approve_control_checkpoint(
        kind="roadside_diffusion",
        training_run_dir=run,
        validation_gate_path=gate,
        output_dir=tmp_path / "approved",
    )
    assert approved["approved_for_control"] is True
    assert (tmp_path / "approved/checkpoint.pkl").read_bytes() == b"reviewed-checkpoint"
    assert (tmp_path / "approved/probability_calibrator.json").is_file()


def test_roadside_actor_cannot_be_approved_from_training_loss_alone(tmp_path: Path) -> None:
    run, digest = _training_run(tmp_path / "run")
    gate = tmp_path / "shadow.json"
    gate.write_text(
        json.dumps(
            {
                "schema_version": "roadside_actor_shadow_gate_v1",
                "checkpoint_sha256": digest,
                "passed": True,
                "hard_error_count": 0,
                "seed100_access_count": 0,
                "episode_count": 10,
                "collision_rate": 0.0,
                "deadlock_rate": 0.0,
                "illegal_action_count": 0,
                "safety_noninferior": True,
            }
        )
    )
    with pytest.raises(RuntimeError, match="approval failed"):
        approve_control_checkpoint(
            kind="roadside_actor_critic",
            training_run_dir=run,
            validation_gate_path=gate,
            output_dir=tmp_path / "approved",
        )


def test_reservation_actor_requires_hard_plan_filter_audit(tmp_path: Path) -> None:
    run, digest = _training_run(tmp_path / "run")
    gate = tmp_path / "reservation_shadow.json"
    gate.write_text(
        json.dumps(
            {
                "schema_version": "reservation_actor_shadow_gate_v1",
                "checkpoint_sha256": digest,
                "passed": True,
                "hard_error_count": 0,
                "seed100_access_count": 0,
                "episode_count": 100,
                "collision_rate": 0.0,
                "deadlock_rate": 0.0,
                "illegal_action_count": 0,
                "safety_noninferior": True,
                "selected_infeasible_plan_count": 1,
                "diffusion_hard_filter_bypass_count": 0,
            }
        )
    )
    with pytest.raises(RuntimeError, match="approval failed"):
        approve_control_checkpoint(
            kind="roadside_reservation_actor",
            training_run_dir=run,
            validation_gate_path=gate,
            output_dir=tmp_path / "approved",
        )
