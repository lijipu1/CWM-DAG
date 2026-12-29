from __future__ import annotations

from dataclasses import dataclass
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from typing import Any
import warnings

from src.network.metadata import write_json


@dataclass(frozen=True)
class LibsumoImportResult:
    ok: bool
    module: Any | None
    file_path: str | None
    version: str | None
    error_type: str | None
    error_message: str | None
    traceback_text: str | None
    warnings: list[str]

    def to_json(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "file_path": self.file_path,
            "version": self.version,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "traceback": self.traceback_text,
            "warnings": self.warnings,
        }


def import_libsumo_for_runtime() -> LibsumoImportResult:
    return _try_import_libsumo()


def collect_libsumo_diagnostic(project_root: Path) -> dict[str, Any]:
    libsumo_result = _try_import_libsumo()
    sumo_path_result = _tool_version("sumo")
    netconvert_path_result = _tool_version("netconvert")
    return {
        "sys_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_version_full": sys.version,
        "libsumo": libsumo_result.to_json(),
        "sumo": sumo_path_result,
        "netconvert": netconvert_path_result,
        "project_root": str(Path(project_root).resolve()),
    }


def write_libsumo_diagnostic(path: Path, project_root: Path) -> dict[str, Any]:
    diagnostic = collect_libsumo_diagnostic(project_root)
    write_json(path, diagnostic)
    return diagnostic


def find_tool_binary(name: str) -> Path:
    from_path = shutil.which(name)
    if from_path:
        return Path(from_path).resolve()
    candidates: list[Path] = []
    candidates.extend(Path.home().glob(f"anaconda3/envs/*/bin/{name}"))
    candidates.extend(
        Path.home().glob(f"anaconda3/envs/*/lib/python*/site-packages/sumo/bin/{name}")
    )
    for candidate in sorted(candidates):
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"{name} executable not found.")


def get_tool_version(name: str) -> str | None:
    result = _tool_version(name)
    return result.get("version")


def _try_import_libsumo() -> LibsumoImportResult:
    captured_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        try:
            import libsumo  # type: ignore
        except (ImportError, OSError) as exc:
            captured_warnings.extend(str(record.message) for record in records)
            return LibsumoImportResult(
                ok=False,
                module=None,
                file_path=None,
                version=None,
                error_type=type(exc).__name__,
                error_message=str(exc),
                traceback_text=traceback.format_exc(),
                warnings=captured_warnings,
            )
    captured_warnings.extend(str(record.message) for record in records)
    return LibsumoImportResult(
        ok=True,
        module=libsumo,
        file_path=str(Path(libsumo.__file__).resolve()) if getattr(libsumo, "__file__", None) else None,
        version=str(getattr(libsumo, "__version__", "")) or None,
        error_type=None,
        error_message=None,
        traceback_text=None,
        warnings=captured_warnings,
    )


def _tool_version(name: str) -> dict[str, Any]:
    direct_command = _run_command([name, "--version"])
    result: dict[str, Any] = {
        "path_command": direct_command,
        "resolved_binary": None,
        "resolved_version_command": None,
        "version": _first_line(direct_command.get("stdout", "")),
    }
    try:
        binary = find_tool_binary(name)
    except FileNotFoundError as exc:
        result["resolved_error_type"] = type(exc).__name__
        result["resolved_error_message"] = str(exc)
        return result

    resolved_command = _run_command([str(binary), "--version"])
    result["resolved_binary"] = str(binary)
    result["resolved_version_command"] = resolved_command
    resolved_version = _first_line(resolved_command.get("stdout", ""))
    if resolved_version:
        result["version"] = resolved_version
    return result


def _run_command(command: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            check=False,
            text=True,
            capture_output=True,
        )
    except (FileNotFoundError, OSError) as exc:
        return {
            "command": command,
            "ok": False,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
    return {
        "command": command,
        "ok": completed.returncode == 0,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "error_type": None,
        "error_message": None,
    }


def _first_line(text: str) -> str | None:
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return None
