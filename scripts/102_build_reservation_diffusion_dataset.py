#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.reservation_diffusion_dataset_builder import (  # noqa: E402
    build_reservation_diffusion_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the causal reservation-plan Diffusion dataset."
    )
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--phase-replay-v2-dir", type=Path, required=True)
    parser.add_argument("--latent-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_reservation_diffusion_dataset(
        corpus_root=args.corpus_root,
        phase_replay_v2_dir=args.phase_replay_v2_dir,
        latent_dir=args.latent_dir,
        conflict_matrix_path=ROOT / "data/metadata/junction_82_conflict_matrix.json",
        network_path=ROOT / "data/sumo/chongqing_full.net.xml",
        output_dir=args.output_dir,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
