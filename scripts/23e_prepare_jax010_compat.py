from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "integration" / "jax_010_compat"
DREAMER_ROOT = PROJECT_ROOT / "third_party" / "dreamerv3"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline = write_baseline()
    inventory = write_inventory()
    print(json.dumps({"baseline": str(baseline), "inventory": str(inventory)}, indent=2))


def write_baseline() -> Path:
    import jax  # type: ignore
    import jaxlib  # type: ignore

    try:
        import libsumo  # type: ignore
        libsumo_info = {"importable": True, "version": getattr(libsumo, "__version__", None), "path": getattr(libsumo, "__file__", None)}
    except Exception as exc:
        libsumo_info = {"importable": False, "error": f"{type(exc).__name__}: {exc}"}
    status_path = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "integration" / "official_debug_status.json"
    stderr_path = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "integration" / "official_dummy_debug_first.stderr.log"
    payload = {
        "stage": "M8B-0.6_jax_010_compatibility_baseline",
        "dreamerv3_commit": _run(["git", "-C", str(DREAMER_ROOT), "rev-parse", "HEAD"])["stdout"].strip(),
        "dreamerv3_branch": _run(["git", "-C", str(DREAMER_ROOT), "branch", "--show-current"])["stdout"].strip(),
        "requirements_txt_sha256": _sha256(DREAMER_ROOT / "requirements.txt"),
        "requirements_txt": (DREAMER_ROOT / "requirements.txt").read_text(encoding="utf-8"),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "jax_packages": {
            "jax": jax.__version__,
            "jaxlib": jaxlib.__version__,
            "jax-cuda12-plugin": _package_version("jax-cuda12-plugin"),
            "jax-cuda12-pjrt": _package_version("jax-cuda12-pjrt"),
        },
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "gpu": _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"]),
        "libsumo": libsumo_info,
        "previous_error_status": json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {},
        "previous_error_stack": stderr_path.read_text(encoding="utf-8") if stderr_path.exists() else "",
    }
    path = OUT_DIR / "compatibility_baseline.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_inventory() -> Path:
    import jax  # type: ignore

    terms = [
        "jax.jit",
        "jax.pmap",
        "jax.device_put",
        "NamedSharding",
        "PositionalSharding",
        "tree_map",
        "tree_leaves",
        "tree_structure",
        "host_callback",
        "pure_callback",
        "jax.tree.map",
        "jax.tree.leaves",
        "jax.tree.structure",
    ]
    records: list[dict[str, object]] = []
    for folder in (DREAMER_ROOT / "dreamerv3", DREAMER_ROOT / "embodied"):
        for path in folder.rglob("*.py"):
            relative = path.relative_to(PROJECT_ROOT)
            for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
                matches = [term for term in terms if term in line]
                if not matches:
                    continue
                record = _classify_api_call(str(relative), lineno, line.strip(), matches)
                records.append(record)
    payload = {
        "stage": "M8B-0.6_jax_api_inventory",
        "jax_version": jax.__version__,
        "jit_signature": str(inspect.signature(jax.jit)),
        "records": records,
        "needs_fix_count": sum(1 for record in records if record["needs_fix"]),
        "semantic_change_count": sum(1 for record in records if record["affects_algorithm_semantics"]),
    }
    path = OUT_DIR / "jax_api_inventory.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _classify_api_call(file: str, line: int, call: str, matches: list[str]) -> dict[str, object]:
    api = "JAX 0.10.2 compatible or no change required unless runtime failure appears."
    needs_fix = False
    if "jax.jit(fn, arg_shardings, params_sharding, static_argnums, None)" in call:
        needs_fix = True
        api = "jax.jit(fn, in_shardings=arg_shardings, out_shardings=params_sharding, static_argnums=static_argnums)"
    elif "jax.jit(fn, in_shardings, out_shardings, static_argnums, None, donate)" in call:
        needs_fix = True
        api = "jax.jit(fn, in_shardings=in_shardings, out_shardings=out_shardings, static_argnums=static_argnums, donate_argnums=donate)"
    elif "jax.jit(lambda x: x, (original,), mirrored)" in call:
        needs_fix = True
        api = "jax.jit(lambda x: x, in_shardings=(original,), out_shardings=mirrored)"
    elif "jax.jit(lambda x: x, (mirrored,), original)" in call:
        needs_fix = True
        api = "jax.jit(lambda x: x, in_shardings=(mirrored,), out_shardings=original)"
    return {
        "file": file,
        "line": line,
        "matched_terms": matches,
        "current_call": call,
        "jax_0_10_2_api": api,
        "needs_fix": needs_fix,
        "affects_algorithm_semantics": False,
        "note": "Compatibility-only API call syntax or namespace audit; no RSSM/loss/actor/value/lambda-return math is changed.",
    }


def _package_version(name: str) -> str | None:
    result = _run([sys.executable, "-m", "pip", "show", name])
    for line in result["stdout"].splitlines():
        if line.startswith("Version:"):
            return line.split(":", 1)[1].strip()
    return None


def _run(command: list[str]) -> dict[str, object]:
    result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True, check=False)
    return {"command": command, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
