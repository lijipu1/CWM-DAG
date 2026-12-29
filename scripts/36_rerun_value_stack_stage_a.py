#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.vehicle.dreamer_adapter.value_scale_recovery_audit import run_value_scale_recovery_audit  # noqa: E402
from src.agents.vehicle.dreamer_adapter.value_stack import DEFAULT_WORLD_MODEL  # noqa: E402


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_stack_stage_a_rerun"


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerun M8C-3.1 Stage A value-only calibration after value-head outscale fix.")
    parser.add_argument("--config", type=Path, default=Path("configs/vehicle_dreamer.yaml"))
    parser.add_argument("--world-model-checkpoint", type=Path, default=DEFAULT_WORLD_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    result = run_value_scale_recovery_audit(
        config_path=args.config,
        world_model_checkpoint=args.world_model_checkpoint,
        output_dir=args.output_dir,
        value_only_updates=20,
        record_steps=[0, 1, 5, 10, 15, 20],
        stage_name="M8C-3.1_stage_a_value_only_rerun_after_outscale_fix",
        value_updates_csv_name="value_only_20_updates.csv",
    )
    print(result)


if __name__ == "__main__":
    main()
