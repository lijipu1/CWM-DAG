from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.vehicle.dreamer_adapter.m8c_value_support_ab_smoke import DEFAULT_D3_DIR  # noqa: E402
from src.agents.vehicle.dreamer_adapter.m8c_value_support_dynamic_value_only_smoke import (  # noqa: E402
    DEFAULT_D5B_DYNAMIC_SLOW_VALUE_DIR,
    run_m8c_value_support_dynamic_value_only_smoke,
)
from src.agents.vehicle.dreamer_adapter.value_stack import DEFAULT_WORLD_MODEL  # noqa: E402
from src.agents.vehicle.dreamer_adapter.value_stack_stability_500 import DEFAULT_PREVIOUS_RUN_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M8C-D5B Vehicle-specific support + Slow Value EMA value-only smoke.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "vehicle_dreamer.yaml")
    parser.add_argument("--previous-run-dir", type=Path, default=DEFAULT_PREVIOUS_RUN_DIR)
    parser.add_argument("--world-model-checkpoint", type=Path, default=DEFAULT_WORLD_MODEL)
    parser.add_argument("--d3-output-dir", type=Path, default=DEFAULT_D3_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_D5B_DYNAMIC_SLOW_VALUE_DIR)
    args = parser.parse_args()
    result = run_m8c_value_support_dynamic_value_only_smoke(
        config_path=args.config,
        previous_run_dir=args.previous_run_dir,
        world_model_checkpoint=args.world_model_checkpoint,
        d3_output_dir=args.d3_output_dir,
        output_dir=args.output_dir,
        slow_value_ema_update=True,
    )
    print(result)


if __name__ == "__main__":
    main()

