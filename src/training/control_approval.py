from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Mapping


APPROVAL_SCHEMAS = {
    "roadside_diffusion": "diffusion_collision_calibration_v1",
    "roadside_actor_critic": "roadside_actor_shadow_gate_v1",
    "roadside_reservation_actor": "reservation_actor_shadow_gate_v1",
}


def approve_control_checkpoint(
    *,
    kind: str,
    training_run_dir: Path,
    validation_gate_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Promote one best checkpoint only after an independent behavioral gate."""

    if kind not in APPROVAL_SCHEMAS:
        raise ValueError(f"Unsupported control checkpoint kind: {kind}")
    training_run_dir = Path(training_run_dir)
    checkpoint_dir = training_run_dir / "best_checkpoint"
    run = _read(training_run_dir / "run_manifest.json")
    checkpoint = _read(checkpoint_dir / "manifest.json")
    validation = _read(Path(validation_gate_path))
    checkpoint_path = checkpoint_dir / "checkpoint.pkl"
    digest = _sha256(checkpoint_path)
    checks = {
        "training_eligible": bool(run.get("eligible_for_control_review")),
        "training_hard_errors_zero": bool(run.get("all_hard_errors_zero")),
        "checkpoint_hash_valid": digest == checkpoint.get("checkpoint_sha256"),
        "validation_schema": validation.get("schema_version") == APPROVAL_SCHEMAS[kind],
        "validation_checkpoint_match": validation.get("checkpoint_sha256") == digest,
        "validation_passed": bool(validation.get("passed")),
        "validation_hard_errors_zero": int(validation.get("hard_error_count", -1)) == 0,
        "seed100_access_zero": int(validation.get("seed100_access_count", -1)) == 0,
    }
    if kind == "roadside_diffusion":
        guard_source = Path(validation_gate_path).parent / "condition_guard.npz"
        calibrator_source = Path(validation_gate_path).parent / "probability_calibrator.json"
        guard_hash = _sha256(guard_source) if guard_source.is_file() else ""
        calibrator_hash = _sha256(calibrator_source) if calibrator_source.is_file() else ""
        brier_limit = float(validation.get("brier_score_limit", 0.10))
        false_positive_limit = float(
            validation.get("false_positive_rate_limit", 1.0)
        )
        risk_head_source: Path | None = None
        risk_head_hash = ""
        if validation.get("risk_probability_source") == (
            "diffusion_supervised_critical_conflict_head"
        ):
            risk_head_source = Path(
                str(validation.get("risk_head_checkpoint_path", ""))
            )
            risk_checkpoint = risk_head_source / "checkpoint.pkl"
            risk_head_hash = (
                _sha256(risk_checkpoint) if risk_checkpoint.is_file() else ""
            )
        checks.update(
            {
                "calibration_sample_count": int(validation.get("sample_count", 0)) >= 500,
                "brier_score": float(validation.get("brier_score", 1.0))
                <= brier_limit,
                "brier_skill_positive": (
                    "brier_skill_score" not in validation
                    or float(validation["brier_skill_score"]) > 0.0
                ),
                "expected_calibration_error": float(
                    validation.get("expected_calibration_error", 1.0)
                )
                <= 0.05,
                "collision_recall": float(validation.get("collision_recall", 0.0)) >= 0.95,
                "false_positive_rate": float(
                    validation.get("false_positive_rate", 1.0)
                )
                <= false_positive_limit,
                "runtime_trajectory_sample_count": int(
                    validation.get("trajectory_samples", 0)
                )
                >= 32,
                "ood_fail_closed": bool(validation.get("ood_fail_closed")),
                "condition_guard_hash_valid": bool(guard_hash)
                and guard_hash == validation.get("condition_guard_sha256"),
                "probability_calibration_fit_count": int(
                    validation.get("calibration_fit_count", 0)
                )
                >= 128,
                "probability_calibration_gate_disjoint": bool(
                    validation.get("calibration_gate_disjoint")
                ),
                "probability_calibrator_hash_valid": bool(calibrator_hash)
                and calibrator_hash == validation.get("probability_calibrator_sha256"),
                "risk_head_hash_valid": risk_head_source is None
                or (
                    bool(risk_head_hash)
                    and risk_head_hash
                    == validation.get("risk_head_checkpoint_sha256")
                ),
                "risk_head_training_eligible": risk_head_source is None
                or bool(validation.get("risk_head_training_eligible")),
            }
        )
    else:
        checks.update(
            {
                "shadow_episode_count": int(validation.get("episode_count", 0)) >= 100,
                "collision_rate_zero": float(validation.get("collision_rate", 1.0)) == 0.0,
                "deadlock_rate": float(validation.get("deadlock_rate", 1.0)) <= 0.01,
                "illegal_action_count_zero": int(validation.get("illegal_action_count", -1)) == 0,
                "safety_noninferior": bool(validation.get("safety_noninferior")),
            }
        )
        if kind == "roadside_reservation_actor":
            checks.update(
                {
                    "selected_infeasible_plan_count_zero": int(
                        validation.get("selected_infeasible_plan_count", -1)
                    )
                    == 0,
                    "diffusion_hard_filter_bypass_count_zero": int(
                        validation.get("diffusion_hard_filter_bypass_count", -1)
                    )
                    == 0,
                }
            )
    if not all(checks.values()):
        raise RuntimeError(f"Control checkpoint approval failed: {checks}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint_path, output_dir / "checkpoint.pkl")
    if kind == "roadside_diffusion":
        shutil.copy2(guard_source, output_dir / "condition_guard.npz")
        shutil.copy2(calibrator_source, output_dir / "probability_calibrator.json")
        if risk_head_source is not None:
            shutil.copytree(
                risk_head_source,
                output_dir / "risk_head",
                dirs_exist_ok=True,
            )
    approved = {
        **checkpoint,
        "checkpoint_sha256": digest,
        "approved_for_control": True,
        "approval_kind": kind,
        "approval_checks": checks,
        "training_run": str(training_run_dir),
        "validation_gate": str(Path(validation_gate_path)),
        "validation_summary": validation,
        "seed100_access_count": 0,
    }
    if kind == "roadside_diffusion":
        approved["condition_guard_sha256"] = guard_hash
        approved["condition_guard_path"] = "condition_guard.npz"
        approved["probability_calibrator_sha256"] = calibrator_hash
        approved["probability_calibrator_path"] = "probability_calibrator.json"
        if risk_head_source is not None:
            approved["risk_head_checkpoint_sha256"] = risk_head_hash
            approved["risk_head_checkpoint_path"] = "risk_head"
    (output_dir / "manifest.json").write_text(
        json.dumps(approved, indent=2, sort_keys=True), encoding="utf-8"
    )
    return approved


def _read(path: Path) -> Mapping[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
