from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.control_approval import approve_control_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Approve a behaviorally validated control checkpoint")
    parser.add_argument(
        "--kind",
        choices=(
            "roadside_diffusion",
            "roadside_actor_critic",
            "roadside_reservation_actor",
        ),
        required=True,
    )
    parser.add_argument("--training-run-dir", type=Path, required=True)
    parser.add_argument("--validation-gate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = approve_control_checkpoint(
        kind=args.kind,
        training_run_dir=args.training_run_dir.resolve(),
        validation_gate_path=args.validation_gate.resolve(),
        output_dir=args.output_dir.resolve(),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
