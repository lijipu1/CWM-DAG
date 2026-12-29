#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.roadside.latent_export import (  # noqa: E402
    export_roadside_posterior_latents,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export causal v26 Roadside RSSM source posterior latents."
    )
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-compatible-replay-transfer", action="store_true")
    parser.add_argument(
        "--allow-unapproved-development-checkpoint", action="store_true"
    )
    args = parser.parse_args()
    result = export_roadside_posterior_latents(
        replay_path=args.replay.resolve(),
        replay_manifest_path=args.manifest.resolve(),
        checkpoint_dir=args.checkpoint.resolve(),
        output_dir=args.output_dir.resolve(),
        allow_compatible_replay_transfer=(
            args.allow_compatible_replay_transfer
        ),
        allow_unapproved_development_checkpoint=(
            args.allow_unapproved_development_checkpoint
        ),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
