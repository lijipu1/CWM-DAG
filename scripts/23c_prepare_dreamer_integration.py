from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.vehicle_dreamer_integration import (
    collect_dependency_snapshot,
    install_dreamerv3_no_deps,
    write_dreamerv3_source_audit,
    write_environment_boundary,
    write_official_debug_status,
    write_replay_adapter_audit,
    write_safe_install_files,
    write_two_actor_design,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and audit official DreamerV3 integration without changing JAX pins.")
    parser.add_argument("--install", action="store_true", help="Install filtered non-JAX dependencies and DreamerV3 editable with --no-deps.")
    args = parser.parse_args()
    write_environment_boundary()
    write_dreamerv3_source_audit()
    write_two_actor_design()
    write_replay_adapter_audit()
    write_safe_install_files()
    if args.install:
        audit = install_dreamerv3_no_deps()
        print(f"install_status={audit['status']}")
    else:
        collect_dependency_snapshot(
            PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "integration" / "dependency_snapshot_before_install.json",
            label="before_install_no_install_flag",
        )
        print("install_status=not_requested")
    write_official_debug_status()


if __name__ == "__main__":
    main()
