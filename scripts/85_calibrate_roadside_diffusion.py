from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.diffusion_calibration import (  # noqa: E402
    calibrate_diffusion_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Diffusion conflict risk on seed42")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "outputs/hierarchical_dreamer/roadside_diffusion_counterfactual_v1",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=512)
    parser.add_argument("--trajectory-samples", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--calibration-fit-count", type=int, default=256)
    parser.add_argument("--decision-threshold", type=float, default=0.05)
    parser.add_argument("--risk-head-checkpoint", type=Path)
    args = parser.parse_args()
    result = calibrate_diffusion_checkpoint(
        checkpoint_dir=args.checkpoint.resolve(),
        dataset_dir=args.dataset.resolve(),
        output_dir=args.output_dir.resolve(),
        sample_count=args.sample_count,
        trajectory_samples=args.trajectory_samples,
        batch_size=args.batch_size,
        calibration_fit_count=args.calibration_fit_count,
        decision_threshold=args.decision_threshold,
        risk_head_checkpoint_dir=(
            args.risk_head_checkpoint.resolve()
            if args.risk_head_checkpoint
            else None
        ),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
