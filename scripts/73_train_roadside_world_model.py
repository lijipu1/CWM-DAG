from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.roadside.world_model_training import train_roadside_world_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Guarded Roadside official DreamerV3 World Model trainer")
    parser.add_argument("--stage", choices=("smoke", "small_subset", "full_offline"), required=True)
    parser.add_argument("--max-updates", type=int, required=True)
    parser.add_argument(
        "--replay-dir", type=Path,
        default=PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_replay_v1",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_world_model",
    )
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--validation-every", type=int, default=25)
    parser.add_argument("--validation-batch-size", type=int, default=32)
    parser.add_argument("--validation-sample-count", type=int, default=256)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    args = parser.parse_args()
    replay_manifest = json.loads((args.replay_dir / "manifest.json").read_text(encoding="utf-8"))
    replay_path = Path(replay_manifest["replay_path"])
    if not replay_path.is_absolute():
        replay_path = PROJECT_ROOT / replay_path
    result = train_roadside_world_model(
        replay_path=replay_path,
        replay_manifest_path=args.replay_dir / "manifest.json",
        output_dir=args.output_dir,
        stage=args.stage,
        max_updates=args.max_updates,
        validation_every=args.validation_every,
        validation_batch_size=args.validation_batch_size,
        validation_sample_count=args.validation_sample_count,
        checkpoint_every=args.checkpoint_every,
        model_learning_rate=args.learning_rate,
        resume_checkpoint=args.resume_checkpoint,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
