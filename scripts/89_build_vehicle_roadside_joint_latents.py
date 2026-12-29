from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.vehicle.dreamer_adapter.joint_latent_context import (
    build_joint_latent_context,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build causal Vehicle/Roadside joint latents")
    parser.add_argument("--vehicle-config", type=Path, default=ROOT / "configs/vehicle_dreamer.yaml")
    parser.add_argument(
        "--vehicle-world-model",
        type=Path,
        default=ROOT / "outputs/vehicle_dreamer/world_model_full_offline/best_checkpoint",
    )
    parser.add_argument(
        "--roadside-replay-dir",
        type=Path,
        default=ROOT / "outputs/hierarchical_dreamer/roadside_replay_v2",
    )
    parser.add_argument(
        "--roadside-latent-dir",
        type=Path,
        default=ROOT
        / "outputs/hierarchical_dreamer/roadside_source_posterior_latents_v2_20260810",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    result = build_joint_latent_context(
        vehicle_config_path=args.vehicle_config.resolve(),
        vehicle_world_model_checkpoint=args.vehicle_world_model.resolve(),
        roadside_replay_dir=args.roadside_replay_dir.resolve(),
        roadside_latent_dir=args.roadside_latent_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        batch_size=args.batch_size,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
