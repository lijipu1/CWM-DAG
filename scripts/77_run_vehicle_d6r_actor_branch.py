from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.vehicle.dreamer_adapter.m8c_d6_d7_actor_critic_gate import run_vehicle_support_actor_critic_stage
from src.agents.vehicle.dreamer_adapter.value_stack import DEFAULT_WORLD_MODEL


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=("tactical", "motion"), required=True)
    args = parser.parse_args()
    result = run_vehicle_support_actor_critic_stage(
        config_path=ROOT / "configs/vehicle_dreamer.yaml", stage_name="D6",
        max_updates=30, record_steps=(0, 5, 10, 15, 20, 25, 30),
        input_checkpoint=ROOT / "outputs/vehicle_dreamer/m8c_d5b_value_support_slow_value_ema_smoke/final_checkpoint",
        output_dir=ROOT / f"outputs/vehicle_dreamer/m8c_d6r_{args.branch}_only_20260810",
        world_model_checkpoint=DEFAULT_WORLD_MODEL, parent_actor_optimizer_checkpoint=None,
        gate_output_dir=ROOT / f"outputs/vehicle_dreamer/m8c_d6r_{args.branch}_only_gate_20260810",
        update_actors=True, reset_actor_optimizer=False,
        update_tactical_actor=args.branch == "tactical",
        update_motion_actor=args.branch == "motion",
    )
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
