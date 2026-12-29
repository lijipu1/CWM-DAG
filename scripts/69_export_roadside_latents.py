from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.roadside.latent_export import export_roadside_posterior_latents


def main() -> None:
    parser = argparse.ArgumentParser(description="Export reviewed Roadside RSSM posterior latents")
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_replay_v1",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--allow-compatible-replay-transfer",
        action="store_true",
        help=(
            "Apply an approved frozen RSSM to a different Replay V2 only when "
            "observation/action/causal schemas match exactly."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_posterior_latents",
    )
    args = parser.parse_args()
    replay_manifest = json.loads((args.replay_dir / "manifest.json").read_text(encoding="utf-8"))
    replay_path = Path(replay_manifest["replay_path"])
    if not replay_path.is_absolute():
        replay_path = PROJECT_ROOT / replay_path
    result = export_roadside_posterior_latents(
        replay_path=replay_path,
        replay_manifest_path=args.replay_dir / "manifest.json",
        checkpoint_dir=args.checkpoint,
        output_dir=args.output_dir,
        allow_compatible_replay_transfer=args.allow_compatible_replay_transfer,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
