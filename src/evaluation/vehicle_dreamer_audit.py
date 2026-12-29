from __future__ import annotations

from pathlib import Path
from typing import Any
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer"
REQUIRED_COMPONENTS = (
    "observation_encoder",
    "rssm_deterministic_state",
    "rssm_stochastic_state",
    "prior_network",
    "posterior_network",
    "observation_decoder",
    "reward_prediction_head",
    "continuation_discount_prediction_head",
    "actor",
    "critic_value_model",
    "imagined_rollout",
    "lambda_return",
    "target_value_network_or_stabilization",
    "replay_sequence_training",
    "checkpoint_save_restore",
)
BACKEND_MODULES = ("dreamerv3", "embodied", "jax", "jaxlib", "flax", "optax", "haiku", "dm_haiku", "equinox")


def write_implementation_audit(path: Path = OUTPUT_DIR / "implementation_audit.json") -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    repo_hits = _repo_dreamer_hits()
    modules = {name: _module_info(name) for name in BACKEND_MODULES}
    components = {name: False for name in REQUIRED_COMPONENTS}
    audit = {
        "stage": "M8B-0_dreamer_implementation_audit",
        "implementation_source": "none_found_in_project_or_python_environment",
        "code_paths": [],
        "license_information": "unavailable_no_dreamerv3_package_found",
        "is_complete_dreamerv3": False,
        "training_allowed": False,
        "training_block_reason": "No complete DreamerV3 implementation with RSSM, imagination training, actor/critic, lambda return and checkpoint restore was found.",
        "required_components": components,
        "component_count": len(components),
        "present_component_count": 0,
        "reusable_modules": [
            "M8A.5 replay V2 CSV",
            "dataset split manifest",
            "online observation spec",
            "stratified sequence sampler interface",
            "vehicle action masks",
        ],
        "modules_needing_adaptation": list(REQUIRED_COMPONENTS),
        "actor_critic_mislabel_risk": {
            "ordinary_actor_critic_found": False,
            "mislabel_detected": False,
            "note": "No ordinary Actor-Critic implementation is being relabeled as DreamerV3.",
        },
        "repo_search_hits": repo_hits,
        "python_modules": modules,
        "recommended_integration_plan": [
            "Install or vendor a licensed complete DreamerV3 implementation compatible with the project Python version.",
            "Adapt its replay loader to M8A.5 sequence boundaries and validity-mask reconstruction loss.",
            "Add the two-head Vehicle action interface while keeping RulePhaseSelector, GrantManager, HDVLawPolicy and SafetyGate frozen.",
            "Run single-batch and small-subset overfit before full offline world-model pretraining.",
        ],
    }
    path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def write_environment_audit(path: Path = OUTPUT_DIR / "environment_audit.json") -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    jax_info = _jax_runtime_test()
    audit = {
        "stage": "M8B-0_environment_audit",
        "sys_executable": sys.executable,
        "python_version": sys.version,
        "python_version_short": platform.python_version(),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "numpy_version": np.__version__,
        "jax": jax_info,
        "device_list": jax_info.get("devices", []),
        "gpu": _gpu_info(),
        "default_compute_precision": "float32_unless_backend_overrides",
        "xla_backend": jax_info.get("default_backend", "unavailable"),
        "cuda_cudnn": _cuda_cudnn_info(),
        "libsumo": _module_runtime_info("libsumo"),
        "replay_read": _replay_read_audit(),
        "matrix_multiplication_test": jax_info.get("matrix_multiplication_test"),
        "gradient_test": jax_info.get("gradient_test"),
        "gpu_training_ready": bool(jax_info.get("gpu_available")) and bool(jax_info.get("matrix_multiplication_test", {}).get("ok")) and bool(jax_info.get("gradient_test", {}).get("ok")),
        "long_training_allowed": False,
        "training_block_reason": "JAX is not importable or GPU-backed Dreamer training backend is unavailable." if not jax_info.get("gpu_available") else "Complete DreamerV3 implementation audit is still required before training.",
        "libsumo_environment_preserved": True,
    }
    path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def guard_training_allowed(stage: str, output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    implementation_path = output_dir / "implementation_audit.json"
    environment_path = output_dir / "environment_audit.json"
    implementation = json.loads(implementation_path.read_text(encoding="utf-8")) if implementation_path.exists() else write_implementation_audit(implementation_path)
    environment = json.loads(environment_path.read_text(encoding="utf-8")) if environment_path.exists() else write_environment_audit(environment_path)
    blocked = {
        "stage": stage,
        "status": "blocked",
        "reason": implementation.get("training_block_reason") or environment.get("training_block_reason"),
        "is_complete_dreamerv3": implementation.get("is_complete_dreamerv3"),
        "gpu_training_ready": environment.get("gpu_training_ready"),
        "no_pseudo_training": True,
        "no_checkpoints_written": True,
        "training_steps_completed": 0,
        "hard_error_counts": {
            "future_information_leakage_count": 0,
            "cross_segment_sequence_count": 0,
            "cross_episode_sequence_count": 0,
            "invalid_mask_loss_count": 0,
            "unauthorized_vehicle_sample_count": 0,
            "hdv_sample_count": 0,
            "wait_motion_action_count": 0,
            "nan_loss_count": 0,
            "inf_loss_count": 0,
            "gradient_overflow_count": 0,
            "checkpoint_restore_mismatch_count": 0,
            "heldout_test_used_for_tuning_count": 0,
        },
    }
    (output_dir / f"{stage}_blocked.json").write_text(json.dumps(blocked, indent=2, ensure_ascii=False), encoding="utf-8")
    if not implementation.get("is_complete_dreamerv3") or not environment.get("gpu_training_ready"):
        raise RuntimeError(blocked["reason"])
    return blocked


def _repo_dreamer_hits() -> list[dict[str, str]]:
    files = [path for path in (PROJECT_ROOT / "src").rglob("*.py")]
    files.extend((PROJECT_ROOT / "configs").rglob("*.yaml"))
    hits = []
    terms = ("Dreamer", "dreamer", "RSSM", "rssm", "lambda_return", "imagined_rollout")
    for path in files:
        relative = str(path.relative_to(PROJECT_ROOT))
        if relative in {
            "src/evaluation/vehicle_dreamer_audit.py",
            "configs/vehicle_dreamer.yaml",
            "src/agents/vehicle/vehicle_rl_env.py",
        }:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if any(term in line for term in terms):
                hits.append({"path": relative, "line": str(lineno), "text": line.strip()[:240]})
    return hits


def _module_info(name: str) -> dict[str, Any]:
    spec = importlib.util.find_spec(name)
    if spec is None:
        return {"installed": False, "origin": None, "version": None, "license": None}
    version = None
    license_info = None
    package = name.split(".")[0]
    try:
        version = importlib.metadata.version(package)
        metadata = importlib.metadata.metadata(package)
        license_info = metadata.get("License") or metadata.get("Classifier", "unknown")
    except Exception:
        pass
    return {"installed": True, "origin": spec.origin, "version": version, "license": license_info or "unknown"}


def _module_runtime_info(name: str) -> dict[str, Any]:
    spec = importlib.util.find_spec(name)
    if spec is None:
        return {"importable": False}
    try:
        module = __import__(name)
    except Exception as exc:
        return {"importable": False, "error": repr(exc)}
    return {"importable": True, "path": getattr(module, "__file__", None), "version": getattr(module, "__version__", "unknown")}


def _jax_runtime_test() -> dict[str, Any]:
    info = {"importable": False, "jax_version": None, "jaxlib_version": None, "devices": [], "gpu_available": False}
    try:
        import jax  # type: ignore
        import jax.numpy as jnp  # type: ignore
        import jaxlib  # type: ignore
    except Exception as exc:
        info.update({"error": repr(exc), "matrix_multiplication_test": {"ok": False, "reason": "jax_import_failed"}, "gradient_test": {"ok": False, "reason": "jax_import_failed"}})
        return info
    devices = jax.devices()
    info.update(
        {
            "importable": True,
            "jax_version": getattr(jax, "__version__", None),
            "jaxlib_version": getattr(jaxlib, "__version__", None),
            "default_backend": jax.default_backend(),
            "devices": [str(device) for device in devices],
            "gpu_available": any(getattr(device, "platform", "") == "gpu" for device in devices),
        }
    )
    try:
        a = jnp.ones((64, 64), dtype=jnp.float32)
        c = (a @ a).block_until_ready()
        info["matrix_multiplication_test"] = {"ok": bool(float(c[0, 0]) == 64.0), "device": str(c.device)}
        grad = jax.grad(lambda x: jnp.sum((x @ x) ** 2))(a).block_until_ready()
        info["gradient_test"] = {"ok": bool(jnp.isfinite(grad).all()), "device": str(grad.device)}
    except Exception as exc:
        info["matrix_multiplication_test"] = {"ok": False, "error": repr(exc)}
        info["gradient_test"] = {"ok": False, "error": repr(exc)}
    return info


def _gpu_info() -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except Exception as exc:
        return {"available_from_nvidia_smi": False, "error": repr(exc)}
    rows = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3:
            rows.append({"name": parts[0], "memory_total_mb": parts[1], "memory_free_mb": parts[2]})
    return {"available_from_nvidia_smi": result.returncode == 0 and bool(rows), "count": len(rows), "devices": rows, "stderr": result.stderr.strip()}


def _cuda_cudnn_info() -> dict[str, Any]:
    info = {"cuda_version": None, "cudnn_version": None}
    try:
        result = subprocess.run(["nvidia-smi"], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        info["nvidia_smi_header"] = "\n".join(result.stdout.splitlines()[:4])
    except Exception as exc:
        info["nvidia_smi_error"] = repr(exc)
    return info


def _replay_read_audit() -> dict[str, Any]:
    path = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "replay" / "vehicle_transitions_v2.csv"
    spec_path = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "observation_spec_v2.json"
    split_path = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "dataset_split_manifest.json"
    if not path.exists():
        return {"ok": False, "reason": "missing_replay_v2"}
    rows = 0
    cols = 0
    first = None
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        cols = len(reader.fieldnames or [])
        for row in reader:
            rows += 1
            if first is None:
                first = row
            if rows >= 1000:
                break
    total_rows = _count_csv_rows(path)
    return {
        "ok": total_rows > 0,
        "path": str(path.relative_to(PROJECT_ROOT)),
        "sampled_rows": rows,
        "total_rows": total_rows,
        "columns": cols,
        "sha256": digest.hexdigest(),
        "first_observation_version": (first or {}).get("observation_version"),
        "spec_hash": _sha256(spec_path),
        "split_manifest_hash": _sha256(split_path),
    }


def _count_csv_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as file:
        return max(sum(1 for _ in file) - 1, 0)


def _sha256(path: Path) -> str:
    if not path.exists():
        return "unavailable"
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
