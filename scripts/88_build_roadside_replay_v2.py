from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.roadside.replay_v2 import build_roadside_replay_v2


def main() -> None:
    parser = argparse.ArgumentParser(description="Build causal Roadside Replay V2")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=ROOT / "outputs/hierarchical_dreamer/roadside_replay_v1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/hierarchical_dreamer/roadside_replay_v2",
    )
    args = parser.parse_args()
    manifest = build_roadside_replay_v2(
        source_replay_path=args.source_dir / "roadside_replay_v1.npz",
        source_manifest_path=args.source_dir / "manifest.json",
        output_dir=args.output_dir,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
