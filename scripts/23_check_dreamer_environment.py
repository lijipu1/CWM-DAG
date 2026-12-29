from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.vehicle_dreamer_audit import OUTPUT_DIR, write_environment_audit, write_implementation_audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit DreamerV3 implementation availability and JAX/GPU training environment.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Audit output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    implementation = write_implementation_audit(args.output_dir / "implementation_audit.json")
    environment = write_environment_audit(args.output_dir / "environment_audit.json")
    print(
        "complete_dreamerv3="
        f"{implementation['is_complete_dreamerv3']} "
        f"jax_importable={environment['jax']['importable']} "
        f"gpu_training_ready={environment['gpu_training_ready']} "
        f"training_allowed={implementation['training_allowed'] and environment['gpu_training_ready']}"
    )


if __name__ == "__main__":
    main()

