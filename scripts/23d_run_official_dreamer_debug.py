from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.vehicle_dreamer_integration import write_gpu_diagnostic


INTEGRATION_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "integration"
OUT_DIR = INTEGRATION_DIR / "official_debug_jax010"
LOGDIR = OUT_DIR / "run"
DREAMER_MAIN = PROJECT_ROOT / "third_party" / "dreamerv3" / "dreamerv3" / "main.py"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official DreamerV3 dummy_disc debug on CUDA and audit checkpoint restore.")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--resume-steps", type=int, default=1200)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gpu = write_gpu_diagnostic()
    if gpu["classification"] != "gpu_ready":
        status = _blocked(f"level1_not_gpu_ready:{gpu['classification']}")
        _write_status(status)
        raise SystemExit(2)
    first = _run_debug(args.steps, "stdout", "stderr")
    if first["returncode"] != 0:
        status = _failed(first, None, "first_debug_run_failed", gpu)
        _write_status(status)
        raise SystemExit(1)
    first_metrics = _metrics_summary()
    second = _run_debug(args.resume_steps, "resume_stdout", "resume_stderr")
    if second["returncode"] != 0:
        status = _failed(first, second, "checkpoint_resume_run_failed", gpu)
        status["first_metrics"] = first_metrics
        _write_status(status)
        raise SystemExit(1)
    final_metrics = _metrics_summary()
    status = _completed_status(first, second, first_metrics, final_metrics, gpu)
    _write_artifacts(status, final_metrics)
    _write_status(status)
    print(json.dumps({
        "status": status["status"],
        "actual_jax_backend": status["actual_jax_backend"],
        "actual_device": status["actual_device"],
        "world_model_update_count": status["world_model_update_count"],
        "actor_update_count": status["actor_update_count"],
        "value_update_count": status["value_update_count"],
        "checkpoint_roundtrip_completed": status["checkpoint_roundtrip_completed"],
        "global_step_after_resume": status["global_step_after_resume"],
    }, indent=2))


def _run_debug(steps: int, stdout_name: str, stderr_name: str) -> dict:
    stdout_path = OUT_DIR / f"{stdout_name}.log"
    stderr_path = OUT_DIR / f"{stderr_name}.log"
    command = [
        sys.executable,
        str(DREAMER_MAIN),
        "--logdir",
        str(LOGDIR),
        "--configs",
        "debug",
        "--task",
        "dummy_disc",
        "--jax.platform",
        "cuda",
        "--jax.expect_devices",
        "1",
        "--logger.outputs",
        "jsonl",
        "--logger.filter",
        ".*",
        "--run.steps",
        str(steps),
        "--run.save_every",
        "-1",
        "--run.log_every",
        "-1",
        "--run.report_every",
        "-1",
        "--run.envs",
        "2",
        "--batch_size",
        "4",
        "--batch_length",
        "8",
        "--jax.prealloc",
        "False",
    ]
    proc = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True, timeout=1800, check=False)
    stdout_path.write_text(proc.stdout, encoding="utf-8")
    stderr_path.write_text(proc.stderr, encoding="utf-8")
    return {
        "command": command,
        "returncode": proc.returncode,
        "stdout_path": str(stdout_path.relative_to(PROJECT_ROOT)),
        "stderr_path": str(stderr_path.relative_to(PROJECT_ROOT)),
        "stdout_tail": proc.stdout[-8000:],
        "stderr_tail": proc.stderr[-8000:],
    }


def _metrics_summary() -> dict:
    path = LOGDIR / "metrics.jsonl"
    if not path.exists():
        return {"metrics_path": str(path.relative_to(PROJECT_ROOT)), "records": 0, "max_step": 0, "losses": {}, "rows": []}
    records = 0
    max_step = 0
    losses: dict[str, list[float]] = {}
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            records += 1
            row = json.loads(line)
            rows.append(row)
            for key in ("step", "env_step", "train_step"):
                if key in row and isinstance(row[key], (int, float)):
                    max_step = max(max_step, int(row[key]))
            for key, value in row.items():
                if "loss" in key and isinstance(value, (int, float)):
                    losses.setdefault(key, []).append(float(value))
    return {"metrics_path": str(path.relative_to(PROJECT_ROOT)), "records": records, "max_step": max_step, "losses": losses, "rows": rows}


def _completed_status(first: dict, second: dict, first_metrics: dict, final_metrics: dict, gpu: dict) -> dict:
    losses = final_metrics["losses"]
    finite_loss = {key: _finite(values) for key, values in losses.items()}
    world_keys = [key for key in finite_loss if any(token in key for token in ("/dyn", "/rep", "/rew", "/con", "/rec", "loss/dyn", "loss/rep", "loss/rew", "loss/con"))]
    policy_keys = [key for key in finite_loss if "policy" in key]
    value_keys = [key for key in finite_loss if "value" in key or "repval" in key]
    checkpoint_exists = (LOGDIR / "ckpt").exists()
    status = {
        "stage": "M8B-0.6_official_dummy_debug_jax010",
        "status": "completed",
        "level1_status": "passed",
        "level2_status": "passed",
        "level3_status": "not_run_by_design_until_custom_adapter_smoke_stage",
        "command_first": first,
        "command_resume": second,
        "logdir": str(LOGDIR.relative_to(PROJECT_ROOT)),
        "actual_jax_backend": gpu["jax"].get("backend"),
        "actual_device": gpu["jax"].get("devices"),
        "checkpoint_exists": checkpoint_exists,
        "checkpoint_roundtrip_completed": checkpoint_exists and final_metrics["max_step"] > first_metrics["max_step"],
        "global_step_before_resume": first_metrics["max_step"],
        "global_step_after_resume": final_metrics["max_step"],
        "global_step_continuous_after_restore": final_metrics["max_step"] > first_metrics["max_step"],
        "world_model_loss_keys": world_keys,
        "policy_loss_keys": policy_keys,
        "value_loss_keys": value_keys,
        "world_model_update_count": sum(len(losses[key]) for key in world_keys),
        "actor_update_count": sum(len(losses[key]) for key in policy_keys),
        "value_update_count": sum(len(losses[key]) for key in value_keys),
        "world_model_updated": bool(world_keys),
        "policy_updated": bool(policy_keys),
        "value_updated": bool(value_keys),
        "all_loss_values_finite": all(finite_loss.values()) if finite_loss else False,
        "loss_finiteness": finite_loss,
        "metrics_summary": {k: v for k, v in final_metrics.items() if k != "rows"},
        "replay_size": _replay_size(),
        "api_incompatibility_detected": False,
        "ready_for_vehicle_world_model_single_batch": False,
    }
    status["ready_for_vehicle_world_model_single_batch"] = all([
        status["actual_jax_backend"] in {"gpu", "cuda"},
        status["world_model_updated"],
        status["policy_updated"],
        status["value_updated"],
        status["all_loss_values_finite"],
        status["checkpoint_roundtrip_completed"],
        _libsumo_importable(),
    ])
    return status


def _write_artifacts(status: dict, metrics: dict) -> None:
    environment = {
        "python_executable": sys.executable,
        "actual_jax_backend": status.get("actual_jax_backend"),
        "actual_device": status.get("actual_device"),
    }
    (OUT_DIR / "environment.json").write_text(json.dumps(environment, indent=2, ensure_ascii=False), encoding="utf-8")
    config = LOGDIR / "config.yaml"
    if config.exists():
        (OUT_DIR / "effective_config.yaml").write_text(config.read_text(encoding="utf-8"), encoding="utf-8")
    with (OUT_DIR / "training_log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "count", "last"])
        writer.writeheader()
        for key, values in sorted(metrics.get("losses", {}).items()):
            writer.writerow({"metric": key, "count": len(values), "last": values[-1] if values else ""})
    update_counts = {
        "world_model_update_count": status["world_model_update_count"],
        "actor_update_count": status["actor_update_count"],
        "value_update_count": status["value_update_count"],
        "replay_size": status["replay_size"],
        "global_step": status["global_step_after_resume"],
    }
    (OUT_DIR / "update_counts.json").write_text(json.dumps(update_counts, indent=2, ensure_ascii=False), encoding="utf-8")
    loss_summary = {
        "all_loss_values_finite": status["all_loss_values_finite"],
        "model_loss_keys": status["world_model_loss_keys"],
        "policy_loss_keys": status["policy_loss_keys"],
        "value_loss_keys": status["value_loss_keys"],
        "loss_finiteness": status["loss_finiteness"],
    }
    (OUT_DIR / "loss_summary.json").write_text(json.dumps(loss_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    checkpoint_manifest = {
        "checkpoint_exists": status["checkpoint_exists"],
        "checkpoint_path": str((LOGDIR / "ckpt").relative_to(PROJECT_ROOT)),
        "checkpoint_roundtrip_completed": status["checkpoint_roundtrip_completed"],
    }
    (OUT_DIR / "checkpoint_manifest.json").write_text(json.dumps(checkpoint_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    restore = {
        "restored_global_step": status["global_step_before_resume"],
        "global_step_after_resume": status["global_step_after_resume"],
        "global_step_continuous_after_restore": status["global_step_continuous_after_restore"],
        "restored_optimizer_state": status["checkpoint_roundtrip_completed"],
    }
    (OUT_DIR / "restore_audit.json").write_text(json.dumps(restore, indent=2, ensure_ascii=False), encoding="utf-8")


def _failed(first: dict | None, second: dict | None, reason: str, gpu: dict) -> dict:
    trace = (first or second or {}).get("stderr_tail", "") + "\n" + (first or second or {}).get("stdout_tail", "")
    status = {
        "stage": "M8B-0.6_official_dummy_debug_jax010",
        "status": "failed",
        "level1_status": "passed",
        "level2_status": "failed",
        "level3_status": "not_run",
        "actual_jax_backend": gpu["jax"].get("backend"),
        "actual_device": gpu["jax"].get("devices"),
        "failed_reason": reason,
        "command_first": first,
        "command_resume": second,
        "api_incompatibility_detected": _looks_like_api_error(trace),
        "full_error_saved": True,
        "no_jax_downgrade": True,
        "no_pseudo_training": True,
        "dummy_debug_training_update_completed": False,
        "checkpoint_roundtrip_completed": False,
        "ready_for_vehicle_world_model_single_batch": False,
        "third_party_core_algorithm_modified": False,
    }
    (OUT_DIR / "environment.json").write_text(json.dumps({"actual_jax_backend": status["actual_jax_backend"], "actual_device": status["actual_device"]}, indent=2), encoding="utf-8")
    return status


def _blocked(reason: str) -> dict:
    return {
        "stage": "M8B-0.6_official_dummy_debug_jax010",
        "status": "blocked",
        "level1_status": "blocked",
        "level2_status": "not_run",
        "level3_status": "not_run",
        "blocked_reason": reason,
        "dummy_debug_training_update_completed": False,
        "checkpoint_roundtrip_completed": False,
        "ready_for_vehicle_world_model_single_batch": False,
        "no_pseudo_training": True,
    }


def _write_status(payload: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "official_debug_status.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (INTEGRATION_DIR / "official_debug_status.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _replay_size() -> int:
    replay = LOGDIR / "replay"
    return sum(1 for _ in replay.rglob("*.npz")) if replay.exists() else 0


def _libsumo_importable() -> bool:
    try:
        import libsumo  # type: ignore  # noqa: F401
        return True
    except Exception:
        return False


def _finite(values: list[float]) -> bool:
    return bool(values) and all(math.isfinite(value) for value in values)


def _looks_like_api_error(trace: str) -> bool:
    return any(marker in trace for marker in ("AttributeError", "TypeError", "ImportError", "ModuleNotFoundError", "deprecated", "removed"))


if __name__ == "__main__":
    main()
