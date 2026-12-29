#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.reservation_curriculum_dataset import (  # noqa: E402
    RESERVATION_ORDERINGS,
    generate_reservation_curriculum_corpus,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate fixed-penetration reservation-plan training episodes."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/hierarchical_dreamer/reservation_training_corpus_v1",
    )
    parser.add_argument(
        "--stage-ids", type=int, nargs="*", default=[3, 4, 5, 6, 7, 8]
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=[7, 13, 21, 42])
    parser.add_argument(
        "--orderings", nargs="*", default=list(RESERVATION_ORDERINGS)
    )
    parser.add_argument(
        "--maximum-icv-wait-seconds",
        type=float,
        default=60.0,
        help=(
            "Per-ICV starvation limit. The formal acceptance default remains 60 s; "
            "larger values are intended only for diagnostic replay."
        ),
    )
    parser.add_argument(
        "--maximum-safe-gap-preemptions-per-vehicle",
        type=int,
        default=None,
        help="Optional diagnostic override for per-vehicle reservation preemption.",
    )
    args = parser.parse_args()
    manifest = generate_reservation_curriculum_corpus(
        project_root=ROOT,
        output_root=args.output_dir,
        stage_ids=args.stage_ids,
        seeds=args.seeds,
        orderings=args.orderings,
        maximum_icv_wait_seconds=args.maximum_icv_wait_seconds,
        maximum_safe_gap_preemptions_per_vehicle=(
            args.maximum_safe_gap_preemptions_per_vehicle
        ),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
