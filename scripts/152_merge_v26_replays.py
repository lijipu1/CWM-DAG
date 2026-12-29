#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.roadside.v26_replay_merge import merge_v26_replays  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge causal v26 episode Replays.")
    parser.add_argument("--replay", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[7, 13, 21])
    parser.add_argument("--validation-seed", type=int, default=42)
    args = parser.parse_args()
    result = merge_v26_replays(
        args.replay,
        output_dir=args.output_dir,
        train_seeds=args.train_seeds,
        validation_seed=args.validation_seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
