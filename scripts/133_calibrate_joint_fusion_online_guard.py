#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.joint_fusion_condition_guard import (  # noqa: E402
    calibrate_joint_fusion_online_condition_guard,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate Joint fusion support on train-seed online shadow only."
        )
    )
    parser.add_argument(
        "--offline-guard-manifest",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/evaluation/"
        "joint_fusion_condition_guard_train_v1/"
        "condition_guard_manifest.json",
    )
    parser.add_argument(
        "--train-shadow-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/shadow_gate_p080_fusion_v1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/evaluation/"
        "joint_fusion_condition_guard_online_train_v2",
    )
    parser.add_argument("--online-margin", type=float, default=1.05)
    args = parser.parse_args()
    result = calibrate_joint_fusion_online_condition_guard(
        offline_guard_manifest_path=args.offline_guard_manifest,
        train_shadow_episode_paths=tuple(
            args.train_shadow_dir / f"seed_{seed}" / "shadow_gate.json"
            for seed in (7, 13, 21)
        ),
        output_dir=args.output_dir,
        online_margin=args.online_margin,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
