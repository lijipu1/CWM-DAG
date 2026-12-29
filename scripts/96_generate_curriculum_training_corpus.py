#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.curriculum_dataset import (  # noqa: E402
    generate_curriculum_training_corpus,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the fixed-penetration curriculum training corpus."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "curriculum_v2" / "training_corpus",
    )
    parser.add_argument(
        "--stage-ids", type=int, nargs="*", default=[3, 4, 5, 6, 7, 8]
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=[7, 13, 21, 42])
    args = parser.parse_args()
    result = generate_curriculum_training_corpus(
        project_root=PROJECT_ROOT,
        output_root=args.output_dir,
        stage_ids=args.stage_ids,
        seeds=args.seeds,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
