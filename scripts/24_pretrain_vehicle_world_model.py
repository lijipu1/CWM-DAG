from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.vehicle.dreamer_adapter.world_model_single_batch import (  # noqa: E402
    DEFAULT_OUTPUT_DIR,
    run_single_batch_training,
)
from src.agents.vehicle.dreamer_adapter.world_model_small_subset import (  # noqa: E402
    DEFAULT_SMALL_SUBSET_OUTPUT_DIR,
    run_small_subset_training,
)
from src.agents.vehicle.dreamer_adapter.world_model_full_offline import (  # noqa: E402
    DEFAULT_FULL_OFFLINE_OUTPUT_DIR,
    run_full_offline_training,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain the audited DreamerV3-Vehicle world model.")
    parser.add_argument("--stage", choices=("single_batch", "small_subset", "full"), required=True)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "vehicle_dreamer.yaml")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--resume-only", action="store_true", help="Internal checkpoint restore subprocess mode.")
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--resume-steps", type=int, default=8)
    parser.add_argument("--subset-source-dir", type=Path, default=None, help="Internal small-subset cache source for checkpoint restore.")
    parser.add_argument("--max-updates", type=int, default=None, help="Override stage update count for smoke or formal full offline runs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == "single_batch":
        result = run_single_batch_training(
            config_path=args.config,
            output_dir=args.output_dir,
            resume_from=args.resume_from,
            resume_only=args.resume_only,
            resume_steps=args.resume_steps,
        )
    elif args.stage == "small_subset":
        output_dir = args.output_dir if args.output_dir != DEFAULT_OUTPUT_DIR else DEFAULT_SMALL_SUBSET_OUTPUT_DIR
        result = run_small_subset_training(
            config_path=args.config,
            output_dir=output_dir,
            resume_from=args.resume_from,
            resume_only=args.resume_only,
            resume_steps=args.resume_steps,
            subset_source_dir=args.subset_source_dir,
        )
    else:
        output_dir = args.output_dir if args.output_dir != DEFAULT_OUTPUT_DIR else DEFAULT_FULL_OFFLINE_OUTPUT_DIR
        result = run_full_offline_training(
            config_path=args.config,
            output_dir=output_dir,
            resume_from=args.resume_from,
            resume_only=args.resume_only,
            resume_steps=args.resume_steps,
            max_updates=args.max_updates,
        )
    print(result)


if __name__ == "__main__":
    main()
