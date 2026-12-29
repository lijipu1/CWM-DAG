#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.network.metadata import write_json
from src.phase.phase_library import build_phase_library


def main() -> int:
    args = parse_args()
    phase_library = build_phase_library(
        movement_map_path=PROJECT_ROOT / "data" / "metadata" / "movement_map.json",
        conflict_matrix_path=PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json",
        output_path=PROJECT_ROOT / "data" / "metadata" / "junction_82_phase_library.json",
    )
    manifest = write_m5_manifest(PROJECT_ROOT / "outputs" / "hdv_rule_validation" / "m5_manifest.json")
    print("Phase library written.")
    print(f"phase_count: {phase_library['phase_count']}")
    print(f"maximum_parallel_movements: {phase_library['maximum_parallel_movements']}")
    print(f"m5_manifest: {manifest['manifest_path']}")
    return 0


def write_m5_manifest(path: Path) -> dict[str, Any]:
    paths = {
        "hdv_rules_config": PROJECT_ROOT / "configs" / "hdv_rules.yaml",
        "sumo_net": PROJECT_ROOT / "data" / "sumo" / "chongqing_full.net.xml",
        "movement_map": PROJECT_ROOT / "data" / "metadata" / "movement_map.json",
        "conflict_matrix": PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json",
        "conflict_zones": PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_zones.json",
    }
    manifest = {
        "stage": "M5_HDV_rule_model",
        "manifest_path": str(path),
        "git_commit": _git_commit(),
        "hashes": {name: _sha256(file_path) for name, file_path in paths.items()},
        "preserved_outputs": {
            "hdv_rules_config": str(paths["hdv_rules_config"]),
            "conflict_matrix": str(paths["conflict_matrix"]),
            "conflict_zones": str(paths["conflict_zones"]),
            "hdv_rule_validation_dir": str(PROJECT_ROOT / "outputs" / "hdv_rule_validation"),
        },
    }
    write_json(path, manifest)
    return manifest


def _sha256(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"exists": False, "path": str(path), "sha256": None}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"exists": True, "path": str(path), "sha256": digest}


def _git_commit() -> dict[str, Any]:
    completed = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        return {
            "available": False,
            "commit": None,
            "error": completed.stderr.strip() or completed.stdout.strip(),
        }
    return {"available": True, "commit": completed.stdout.strip(), "error": None}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Junction 82 static ICV virtual phase library.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
