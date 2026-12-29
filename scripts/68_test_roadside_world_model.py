from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.roadside.world_model import run_roadside_world_model_single_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Roadside official DreamerV3 world-model single-batch interface")
    parser.add_argument("--replay-dir", type=Path, default=PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_replay_v1")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_world_model_single_batch")
    parser.add_argument("--updates", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.updates <= 10:
        raise ValueError("This guarded interface permits only 1-10 updates.")
    result = run_roadside_world_model_single_batch(
        replay_path=args.replay_dir / "roadside_replay_v1.npz",
        replay_manifest_path=args.replay_dir / "manifest.json",
        output_dir=args.output_dir,
        updates=args.updates,
    )
    print(json.dumps({"updates": result["updates"], "initial_train_loss": result["initial_train"]["total_model_loss"], "final_train_loss": result["final_train"]["total_model_loss"], "hard_errors": result["hard_error_counts"]}, indent=2))


if __name__ == "__main__":
    main()
