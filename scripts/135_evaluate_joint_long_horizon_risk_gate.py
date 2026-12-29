#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.joint_long_horizon_risk_gate import (  # noqa: E402
    evaluate_joint_long_horizon_classification_gate,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen seed42 long-horizon classification gate."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=ROOT
        / "configs/experiments/"
        "joint_long_horizon_risk_seed42_gate_protocol_v1.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/evaluation/"
        "joint_long_horizon_risk_seed42_gate_v1",
    )
    args = parser.parse_args()
    result = evaluate_joint_long_horizon_classification_gate(
        project_root=ROOT,
        protocol_path=args.protocol,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
