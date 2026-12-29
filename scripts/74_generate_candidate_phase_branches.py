from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.counterfactual_branch_runner import run_counterfactual_branches


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate audited SUMO candidate-phase branch rollouts")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--horizon-steps", type=int, default=25)
    parser.add_argument("--maximum-branch-points", type=int, default=8)
    parser.add_argument("--minimum-spacing-seconds", type=float, default=10.0)
    args = parser.parse_args()
    result = run_counterfactual_branches(project_root=ROOT, config_path=args.config, output_dir=args.output_dir, horizon_steps=args.horizon_steps, maximum_branch_points=args.maximum_branch_points, minimum_branch_spacing_seconds=args.minimum_spacing_seconds)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
