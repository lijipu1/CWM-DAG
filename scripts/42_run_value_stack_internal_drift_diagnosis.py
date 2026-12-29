#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.vehicle.dreamer_adapter.value_stack import DEFAULT_WORLD_MODEL  # noqa: E402
from src.agents.vehicle.dreamer_adapter.value_stack_internal_drift_diagnosis import (  # noqa: E402
    DEFAULT_INTERNAL_DRIFT_OUTPUT_DIR,
    run_value_stack_internal_drift_diagnosis,
)
from src.agents.vehicle.dreamer_adapter.value_stack_stability_500 import DEFAULT_PREVIOUS_RUN_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="M8C-3.8 ValueStack / Slow Value / Bootstrap temporal drift diagnosis.")
    parser.add_argument("--config", type=Path, default=Path("configs/vehicle_dreamer.yaml"))
    parser.add_argument("--previous-run-dir", type=Path, default=DEFAULT_PREVIOUS_RUN_DIR)
    parser.add_argument("--world-model-checkpoint", type=Path, default=DEFAULT_WORLD_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_INTERNAL_DRIFT_OUTPUT_DIR)
    args = parser.parse_args()
    result = run_value_stack_internal_drift_diagnosis(
        config_path=args.config,
        previous_run_dir=args.previous_run_dir,
        world_model_checkpoint=args.world_model_checkpoint,
        output_dir=args.output_dir,
    )
    print(result)


if __name__ == "__main__":
    main()
