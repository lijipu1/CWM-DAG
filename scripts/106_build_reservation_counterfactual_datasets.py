#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.reservation_counterfactual_dataset_builder import (  # noqa: E402
    build_reservation_counterfactual_datasets,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build reservation Diffusion and Actor counterfactual datasets."
    )
    parser.add_argument("--branch-dir", type=Path, required=True)
    parser.add_argument("--phase-replay-v2-dir", type=Path, required=True)
    parser.add_argument("--latent-dir", type=Path, required=True)
    parser.add_argument("--diffusion-output-dir", type=Path, required=True)
    parser.add_argument("--actor-output-dir", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=25)
    parser.add_argument("--maximum-agents", type=int, default=32)
    args = parser.parse_args()
    result = build_reservation_counterfactual_datasets(
        branch_dir=args.branch_dir,
        phase_replay_v2_dir=args.phase_replay_v2_dir,
        latent_dir=args.latent_dir,
        conflict_matrix_path=ROOT
        / "data/metadata/junction_82_conflict_matrix.json",
        network_path=ROOT / "data/sumo/chongqing_full.net.xml",
        diffusion_output_dir=args.diffusion_output_dir,
        actor_output_dir=args.actor_output_dir,
        horizon=args.horizon,
        maximum_agents=args.maximum_agents,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
