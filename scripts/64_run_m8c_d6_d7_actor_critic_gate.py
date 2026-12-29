from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.vehicle.dreamer_adapter.m8c_d6_d7_actor_critic_gate import (  # noqa: E402
    DEFAULT_D5B_DIR,
    DEFAULT_D6_DIR,
    DEFAULT_D7_DIR,
    DEFAULT_GATE_DIR,
    run_m8c_d6_d7_gate,
)
from src.agents.vehicle.dreamer_adapter.value_stack import DEFAULT_WORLD_MODEL  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M8C-D6 gate and, only if D6 passes, M8C-D7 stability gate.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "vehicle_dreamer.yaml")
    parser.add_argument("--d5b-run-dir", type=Path, default=DEFAULT_D5B_DIR)
    parser.add_argument("--world-model-checkpoint", type=Path, default=DEFAULT_WORLD_MODEL)
    parser.add_argument("--d6-output-dir", type=Path, default=DEFAULT_D6_DIR)
    parser.add_argument("--d7-output-dir", type=Path, default=DEFAULT_D7_DIR)
    parser.add_argument("--gate-output-dir", type=Path, default=DEFAULT_GATE_DIR)
    args = parser.parse_args()
    result = run_m8c_d6_d7_gate(
        config_path=args.config,
        d5b_run_dir=args.d5b_run_dir,
        world_model_checkpoint=args.world_model_checkpoint,
        d6_output_dir=args.d6_output_dir,
        d7_output_dir=args.d7_output_dir,
        gate_output_dir=args.gate_output_dir,
    )
    print(result)


if __name__ == "__main__":
    main()
