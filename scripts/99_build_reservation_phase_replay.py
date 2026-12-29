#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.roadside.reservation_replay import (  # noqa: E402
    build_combined_reservation_phase_replay,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the combined reservation behavior replay for RSSM training."
    )
    parser.add_argument(
        "--corpus-root",
        type=Path,
        default=ROOT / "outputs/hierarchical_dreamer/reservation_training_corpus_v1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/hierarchical_dreamer/reservation_phase_replay_v1",
    )
    args = parser.parse_args()
    manifest = build_combined_reservation_phase_replay(
        corpus_root=args.corpus_root,
        phase_library_path=ROOT / "data/metadata/junction_82_phase_library.json",
        output_dir=args.output_dir,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
