from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTEGRATION_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "integration"
DREAMER_ROOT = PROJECT_ROOT / "third_party" / "dreamerv3"
TRAINING_ENV_NAME = "hdv-dreamer311"
CONDA_EXE = Path("/home/pc/anaconda3/bin/conda")
TRAINING_PYTHON = Path("/home/pc/anaconda3/envs/hdv-dreamer311/bin/python")

JAX_CONSTRAINT_PACKAGES = (
    "jax",
    "jaxlib",
    "jax-cuda12-plugin",
    "jax-cuda12-pjrt",
)

REQUIRED_DREAMER_COMPONENTS = {
    "observation_encoder": ("dreamerv3/rssm.py", ("class Encoder",)),
    "categorical_rssm": ("dreamerv3/rssm.py", ("class RSSM", "OneHot", "classes")),
    "rssm_deterministic_state": ("dreamerv3/rssm.py", ("deter", "entry_space")),
    "rssm_stochastic_state": ("dreamerv3/rssm.py", ("stoch", "classes")),
    "prior_network": ("dreamerv3/rssm.py", ("def _prior", "priorlogit")),
    "posterior_network": ("dreamerv3/rssm.py", ("def _observe", "obslogit")),
    "observation_decoder": ("dreamerv3/rssm.py", ("class Decoder",)),
    "reward_prediction_head": ("dreamerv3/agent.py", ("self.rew", "rewhead")),
    "continuation_discount_prediction_head": ("dreamerv3/agent.py", ("self.con", "conhead")),
    "actor_policy": ("dreamerv3/agent.py", ("self.pol", "policy")),
    "critic_value_model": ("dreamerv3/agent.py", ("self.val", "slowval")),
    "imagined_rollout": ("dreamerv3/rssm.py", ("def imagine",)),
    "lambda_return": ("dreamerv3/agent.py", ("def lambda_return",)),
    "sequence_replay_training": ("dreamerv3/main.py", ("make_replay", "make_stream")),
    "checkpoint_save_restore": ("embodied/run/train.py", ("Checkpoint", "load_or_save", "cp.save")),
}


def write_environment_boundary(path: Path = INTEGRATION_DIR / "environment_boundary.json") -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    audit = {
        "stage": "M8B-0.5_environment_boundary",
        "current_interpreter": {
            "sys_executable": sys.executable,
            "python_version": sys.version,
            "python_version_short": platform.python_version(),
            "conda_prefix": os.environ.get("CONDA_PREFIX"),
        },
        "recommended_training_environment": {
            "conda_env_name": TRAINING_ENV_NAME,
            "python_version": "3.11",
            "python_path": str(TRAINING_PYTHON),
            "exists": TRAINING_PYTHON.exists(),
            "activation_is_not_assumed_by_code": True,
        },
    }
    _write_json(path, audit)
    return audit


def write_gpu_diagnostic(path: Path = INTEGRATION_DIR / "gpu_diagnostic.json") -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    nvidia_smi = _run_command(["nvidia-smi"], timeout=30)
    query = _run_command(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
        timeout=30,
    )
    jax_info = _current_jax_runtime_test()
    devices = sorted(str(path) for path in Path("/dev").glob("nvidia*"))
    classification = _classify_gpu(nvidia_smi, devices, jax_info)
    audit = {
        "stage": "M8B-0.5_gpu_diagnostic",
        "sys_executable": sys.executable,
        "python_version": sys.version,
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "nvidia_smi_found": shutil.which("nvidia-smi") is not None,
        "nvidia_smi": nvidia_smi,
        "nvidia_smi_query": query,
        "nvidia_devices": devices,
        "jax": jax_info,
        "matrix_multiplication_test": jax_info.get("matrix_multiplication_test"),
        "gradient_test": jax_info.get("gradient_test"),
        "classification": classification,
        "gpu_ready": classification == "gpu_ready",
        "driver_unavailable_is_not_gpu_ready": classification != "gpu_ready" if _driver_error(nvidia_smi) else True,
    }
    _write_json(path, audit)
    return audit


def write_dreamerv3_source_audit(path: Path = INTEGRATION_DIR / "dreamerv3_source_audit.json") -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    commit = _git(["rev-parse", "HEAD"], DREAMER_ROOT)
    remote = _git(["remote", "get-url", "origin"], DREAMER_ROOT)
    license_path = DREAMER_ROOT / "LICENSE"
    license_text = license_path.read_text(encoding="utf-8", errors="ignore") if license_path.exists() else ""
    components: dict[str, Any] = {}
    for name, (relative, patterns) in REQUIRED_DREAMER_COMPONENTS.items():
        file_path = DREAMER_ROOT / relative
        text = file_path.read_text(encoding="utf-8", errors="ignore") if file_path.exists() else ""
        evidence = [pattern for pattern in patterns if pattern in text]
        components[name] = {
            "present": len(evidence) == len(patterns),
            "path": str(file_path.relative_to(PROJECT_ROOT)) if file_path.exists() else str(file_path),
            "required_evidence": list(patterns),
            "matched_evidence": evidence,
        }
    present = sum(1 for item in components.values() if item["present"])
    detected_license = "MIT License" if _looks_like_mit_license(license_text) else "unknown"
    audit = {
        "stage": "M8B-0.5_official_dreamerv3_source_audit",
        "source": "danijar/dreamerv3",
        "repository_url": remote.strip() if remote else "https://github.com/danijar/dreamerv3.git",
        "commit_hash": commit.strip(),
        "source_path": str(DREAMER_ROOT.relative_to(PROJECT_ROOT)),
        "license": {
            "path": str(license_path.relative_to(PROJECT_ROOT)) if license_path.exists() else None,
            "preserved": license_path.exists(),
            "detected": detected_license,
            "sha256": _sha256(license_path) if license_path.exists() else None,
        },
        "component_count": len(REQUIRED_DREAMER_COMPONENTS),
        "present_component_count": present,
        "all_required_components_present": present == len(REQUIRED_DREAMER_COMPONENTS),
        "components": components,
        "complete_dreamerv3_source": present == len(REQUIRED_DREAMER_COMPONENTS),
        "runnable_status_deferred_to_environment_audit": True,
        "third_party_core_modified": bool(_git(["status", "--short"], DREAMER_ROOT).strip()),
    }
    _write_json(path, audit)
    return audit


def write_safe_install_files() -> dict[str, Any]:
    INTEGRATION_DIR.mkdir(parents=True, exist_ok=True)
    requirements = (DREAMER_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    installable: list[str] = []
    omitted: list[dict[str, str]] = []
    extra_core = ["ruamel.yaml", "cloudpickle", "psutil"]
    for raw in requirements:
        item = raw.strip()
        if not item or item.startswith("#"):
            continue
        lower = item.lower()
        if lower.startswith("jax") or "jax_cuda" in lower or "jax-cuda" in lower:
            omitted.append({"requirement": item, "reason": "jax_stack_locked_to_0.10.2"})
            continue
        if lower.startswith("numpy"):
            omitted.append({"requirement": item, "reason": "preserve_validated_numpy_jax_runtime"})
            continue
        if lower.startswith("nvidia-cuda"):
            omitted.append({"requirement": item, "reason": "avoid_cuda_toolchain_pin_conflicting_with_validated_gpu_runtime"})
            continue
        if lower.startswith("ale_py") or lower.startswith("autorom") or lower == "av":
            omitted.append({"requirement": item, "reason": "optional_non_dummy_environment_dependency_not_needed_for_dummy_disc_debug"})
            continue
        installable.append(item)
    for item in extra_core:
        if item not in installable:
            installable.append(item)
    filtered_path = INTEGRATION_DIR / "dreamerv3_filtered_requirements.txt"
    constraints_path = INTEGRATION_DIR / "jax_0_10_2_constraints.txt"
    omitted_path = INTEGRATION_DIR / "requirements_omitted.json"
    filtered_path.write_text("\n".join(installable) + "\n", encoding="utf-8")
    constraints_path.write_text("\n".join(f"{pkg}==0.10.2" for pkg in JAX_CONSTRAINT_PACKAGES) + "\n", encoding="utf-8")
    _write_json(omitted_path, {"omitted": omitted, "installable_count": len(installable), "filtered_requirements": str(filtered_path)})
    return {"filtered_requirements": filtered_path, "constraints": constraints_path, "omitted": omitted}


def collect_dependency_snapshot(path: Path, *, label: str) -> dict[str, Any]:
    packages = [
        "jax",
        "jaxlib",
        "jax-cuda12-plugin",
        "jax-cuda12-pjrt",
        "numpy",
        "libsumo",
        "dreamer",
        "dreamerv3",
        "embodied",
        "elements",
        "ninjax",
        "optax",
        "chex",
        "portal",
        "scope",
        "granular",
        "ruamel.yaml",
        "cloudpickle",
        "psutil",
    ]
    snapshot = {
        "label": label,
        "sys_executable": sys.executable,
        "python_version": sys.version,
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "packages": {name: _package_info(name) for name in packages},
        "jax_runtime": _current_jax_runtime_test(),
        "libsumo_runtime": _module_runtime("libsumo"),
    }
    _write_json(path, snapshot)
    return snapshot


def install_dreamerv3_no_deps() -> dict[str, Any]:
    files = write_safe_install_files()
    before = collect_dependency_snapshot(INTEGRATION_DIR / "dependency_snapshot_before_install.json", label="before_install")
    commands = [
        [sys.executable, "-m", "pip", "install", "-r", str(files["filtered_requirements"]), "-c", str(files["constraints"])],
        [sys.executable, "-m", "pip", "install", "-e", str(DREAMER_ROOT), "--no-deps"],
    ]
    results = []
    for command in commands:
        result = _run_command(command, timeout=900)
        results.append(result)
        if result["returncode"] != 0:
            audit = {
                "stage": "M8B-0.5_safe_install",
                "status": "failed",
                "failed_command": command,
                "command_results": results,
                "before": before,
                "jax_downgrade_attempted": False,
                "no_requirements_txt_direct_install": True,
            }
            _write_json(INTEGRATION_DIR / "safe_install_audit.json", audit)
            return audit
    after = collect_dependency_snapshot(INTEGRATION_DIR / "dependency_snapshot_after_install.json", label="after_install")
    jax_versions_ok = all(
        after["packages"].get(pkg, {}).get("version") == "0.10.2" for pkg in JAX_CONSTRAINT_PACKAGES
    )
    gpu_ok = after["jax_runtime"].get("backend") in {"gpu", "cuda"} and any(
        "cuda" in device.lower() or "gpu" in device.lower() for device in after["jax_runtime"].get("devices", [])
    )
    audit = {
        "stage": "M8B-0.5_safe_install",
        "status": "completed" if jax_versions_ok else "failed",
        "command_results": results,
        "before": before,
        "after": after,
        "filtered_requirements": str(files["filtered_requirements"].relative_to(PROJECT_ROOT)),
        "constraints": str(files["constraints"].relative_to(PROJECT_ROOT)),
        "omitted_requirements": files["omitted"],
        "jax_versions_preserved": jax_versions_ok,
        "jax_gpu_backend_after_install": gpu_ok,
        "no_requirements_txt_direct_install": True,
        "editable_install_no_deps": True,
    }
    _write_json(INTEGRATION_DIR / "safe_install_audit.json", audit)
    return audit


def write_two_actor_design(path: Path = INTEGRATION_DIR / "two_actor_design.json") -> dict[str, Any]:
    design = {
        "stage": "M8B-0.5_two_actor_design",
        "preferred方案": "A_shared_RSSM_plus_TacticalActor_plus_MotionActor",
        "方案A": {
            "description": "Shared world model/RSSM with two policy heads: TacticalActor(WAIT/ENTER) and MotionActor(ACCELERATE/KEEP/DECELERATE/STOP).",
            "world_model_action_encoding": {
                "tactical_requested": "2-dim one-hot WAIT/ENTER",
                "motion_requested": "4-dim one-hot when motion_mask=1; all-zero vector when motion_mask=0",
                "motion_mask": "explicit scalar/binary feature and loss mask",
                "executed_control_mode": "separate encoded executed mode, preserving requested ENTER when SafetyGate denies it",
            },
            "wait_masking": "WAIT samples keep motion_action=None, motion vector zeroed, and MotionActor loss weight 0.",
            "safety_denial_logging": "Policy request ENTER is stored separately from actual SUMO_WAIT execution with failed SafetyGate checks.",
            "imagination_masking": "Grant, inside-conflict-zone, tactical and motion masks are applied before sampling; invalid logits are masked out.",
            "critic_design": "Initial adapter uses shared value conditioned on latent state and masks; separate tactical/motion critics remain a documented extension.",
            "reason_for_preference": "Matches M8A.5 semantics without forcing WAIT into a fake motion action.",
        },
        "方案B": {
            "description": "Single joint discrete action space combining tactical and motion choices.",
            "drawbacks": [
                "Requires invalid joint action masking for most states.",
                "Makes WAIT look like a motion-bearing action unless carefully post-processed.",
                "Obscures separate tactical and motion losses.",
            ],
            "status": "comparison_only_not_selected",
        },
        "unchanged_hard_constraints": [
            "RulePhaseSelector remains roadside behavior policy.",
            "GrantManager remains external authorization source.",
            "SafetyGate remains external hard constraint.",
            "HDV and ungranted ICV never call Dreamer actors.",
        ],
    }
    _write_json(path, design)
    return design


def write_replay_adapter_audit(path: Path = INTEGRATION_DIR / "replay_adapter_audit.json") -> dict[str, Any]:
    replay_path = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "replay" / "vehicle_transitions_v2.csv"
    split_path = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "dataset_split_manifest.json"
    summary_path = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "replay" / "replay_v2_summary.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    train_ids = set(split["splits"]["train"]["scenario_ids"])
    validation_ids = set(split["splits"]["validation"]["scenario_ids"])
    test_ids = set(split["splits"]["heldout_test"]["scenario_ids"])
    counts = {"rows": 0, "wait_motion_violations": 0, "hdv_rows": 0, "ungranted_rows": 0}
    split_counts = {"train": 0, "validation": 0, "heldout_test": 0, "unknown": 0}
    segment_episode: dict[str, str] = {}
    with replay_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            counts["rows"] += 1
            scenario_id = row["scenario_id"]
            if scenario_id in train_ids:
                split_counts["train"] += 1
            elif scenario_id in validation_ids:
                split_counts["validation"] += 1
            elif scenario_id in test_ids:
                split_counts["heldout_test"] += 1
            else:
                split_counts["unknown"] += 1
            if row.get("vehicle_type") == "HDV":
                counts["hdv_rows"] += 1
            if row.get("grant_flag") not in {"True", "true", "1"}:
                counts["ungranted_rows"] += 1
            motion_action = row.get("motion_action", "")
            motion_mask = row.get("motion_mask", "")
            if row.get("tactical_action") == "WAIT" and motion_action not in {"", "None", "null"}:
                counts["wait_motion_violations"] += 1
            if row.get("tactical_action") == "WAIT" and "1" in motion_mask:
                counts["wait_motion_violations"] += 1
            key = row["segment_id"]
            previous = segment_episode.setdefault(key, row["episode_id"])
            if previous != row["episode_id"]:
                counts.setdefault("segment_episode_conflicts", 0)
                counts["segment_episode_conflicts"] += 1
    audit = {
        "stage": "M8B-0.5_replay_adapter_audit",
        "replay_path": str(replay_path.relative_to(PROJECT_ROOT)),
        "replay_sha256": _sha256(replay_path),
        "summary_transition_count": summary["transition_count"],
        "row_count": counts["rows"],
        "train_seeds": split["splits"]["train"]["seeds"],
        "validation_seeds": split["splits"]["validation"]["seeds"],
        "heldout_test_seeds": split["splits"]["heldout_test"]["seeds"],
        "split_counts": split_counts,
        "no_cross_segment_sequences": counts.get("segment_episode_conflicts", 0) == 0,
        "no_cross_episode_sequences": counts.get("segment_episode_conflicts", 0) == 0,
        "wait_motion_action_none": counts["wait_motion_violations"] == 0,
        "wait_motion_mask_zero": counts["wait_motion_violations"] == 0,
        "hdv_rows": counts["hdv_rows"],
        "ungranted_rows": counts["ungranted_rows"],
        "contains_only_authorized_icv": counts["hdv_rows"] == 0 and counts["ungranted_rows"] == 0,
        "heldout_test_not_exposed_to_training": set(split["splits"]["train"]["scenario_ids"]).isdisjoint(test_ids),
        "sequence_boundary_policy": "sample within (episode_id, segment_id) only",
    }
    _write_json(path, audit)
    return audit


def write_official_debug_status(path: Path = INTEGRATION_DIR / "official_debug_status.json") -> dict[str, Any]:
    gpu_path = INTEGRATION_DIR / "gpu_diagnostic.json"
    install_path = INTEGRATION_DIR / "safe_install_audit.json"
    gpu = json.loads(gpu_path.read_text(encoding="utf-8")) if gpu_path.exists() else {}
    install = json.loads(install_path.read_text(encoding="utf-8")) if install_path.exists() else {}
    blocked_reasons = []
    if gpu.get("classification") != "gpu_ready":
        blocked_reasons.append(f"level1_not_gpu_ready:{gpu.get('classification')}")
    if install and install.get("status") != "completed":
        blocked_reasons.append("safe_install_not_completed")
    status = {
        "stage": "M8B-0.5_official_dummy_debug",
        "level1_status": "passed" if gpu.get("classification") == "gpu_ready" else "blocked",
        "level2_status": "not_run" if blocked_reasons else "ready_to_run",
        "level3_status": "not_run_until_level2_passes",
        "blocked_reasons": blocked_reasons,
        "dummy_debug_training_update_completed": False,
        "checkpoint_roundtrip_completed": False,
        "world_model_loss_finite": None,
        "policy_loss_finite": None,
        "value_loss_finite": None,
        "no_pseudo_training": True,
    }
    _write_json(path, status)
    return status


def _classify_gpu(nvidia_smi: dict[str, Any], devices: list[str], jax_info: dict[str, Any]) -> str:
    if _driver_error(nvidia_smi):
        return "driver_unavailable"
    if not jax_info.get("importable"):
        return "jax_not_installed"
    if nvidia_smi.get("returncode") != 0 and not devices:
        return "gpu_not_visible"
    if not devices and not nvidia_smi.get("stdout"):
        return "gpu_not_visible"
    backend = str(jax_info.get("backend", "")).lower()
    device_text = " ".join(jax_info.get("devices", [])).lower()
    tests_ok = jax_info.get("matrix_multiplication_test", {}).get("ok") and jax_info.get("gradient_test", {}).get("ok")
    if ("gpu" in backend or "cuda" in backend) and ("cuda" in device_text or "gpu" in device_text) and tests_ok:
        return "gpu_ready"
    if nvidia_smi.get("returncode") == 0 and ("cpu" in device_text or backend == "cpu"):
        return "jax_cuda_incompatible"
    return "cpu_only"


def _driver_error(result: dict[str, Any]) -> bool:
    text = f"{result.get('stdout', '')}\n{result.get('stderr', '')}".lower()
    return "communicate with the nvidia driver" in text or "driver" in text and result.get("returncode") not in {0, None}


def _looks_like_mit_license(text: str) -> bool:
    lowered = text.lower()
    return "permission is hereby granted, free of charge" in lowered and "the software is provided \"as is\"" in lowered


def _current_jax_runtime_test() -> dict[str, Any]:
    info: dict[str, Any] = {"importable": False, "devices": [], "backend": None}
    try:
        import jax  # type: ignore
        import jax.numpy as jnp  # type: ignore
        import jaxlib  # type: ignore
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    info.update({"importable": True, "jax_version": jax.__version__, "jaxlib_version": jaxlib.__version__})
    try:
        devices = jax.devices()
        info["devices"] = [str(device) for device in devices]
        info["backend"] = jax.default_backend()
        arr = jnp.ones((64, 64), dtype=jnp.float32)
        out = (arr @ arr).block_until_ready()
        grad = jax.grad(lambda x: jnp.sum(x * x))(jnp.ones((4,), dtype=jnp.float32)).block_until_ready()
        info["matrix_multiplication_test"] = {"ok": bool(math.isfinite(float(out.sum()))), "sum": float(out.sum()), "device": str(out.device)}
        info["gradient_test"] = {"ok": bool(jnp.isfinite(grad).all()), "sum": float(grad.sum()), "device": str(grad.device)}
    except Exception as exc:
        info["runtime_error"] = f"{type(exc).__name__}: {exc}"
        info["matrix_multiplication_test"] = {"ok": False, "error": info["runtime_error"]}
        info["gradient_test"] = {"ok": False, "error": info["runtime_error"]}
    return info


def _package_info(name: str) -> dict[str, Any]:
    try:
        version = importlib.metadata.version(name)
        metadata = importlib.metadata.metadata(name)
        return {"installed": True, "version": version, "license": metadata.get("License") or metadata.get("License-Expression")}
    except importlib.metadata.PackageNotFoundError:
        return {"installed": False, "version": None}


def _module_runtime(name: str) -> dict[str, Any]:
    try:
        module = __import__(name)
        return {"importable": True, "version": getattr(module, "__version__", None), "path": getattr(module, "__file__", None)}
    except Exception as exc:
        return {"importable": False, "error": f"{type(exc).__name__}: {exc}"}


def _run_command(command: list[str], *, timeout: int) -> dict[str, Any]:
    try:
        proc = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True, timeout=timeout, check=False)
        return {"command": command, "returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
    except Exception as exc:
        return {"command": command, "returncode": -1, "stdout": "", "stderr": f"{type(exc).__name__}: {exc}"}


def _git(args: list[str], cwd: Path) -> str:
    result = _run_command(["git", "-C", str(cwd), *args], timeout=30)
    return result.get("stdout", "").strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
