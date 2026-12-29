from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.vehicle.dreamer_adapter.m8c_d6_d7_actor_critic_gate import (
    D6_LOCAL_RECORD_STEPS,
    D7_LOCAL_RECORD_STEPS,
    run_vehicle_support_actor_critic_stage,
    write_final_gate,
)
from src.agents.vehicle.dreamer_adapter.value_stack import DEFAULT_WORLD_MODEL
from src.agents.vehicle.dreamer_adapter.value_stack_stability_500 import reset_output_dir


def main() -> None:
    d6_output = ROOT / "outputs/vehicle_dreamer/m8c_d6_slow_two_timescale_20260810"
    d7_output = ROOT / "outputs/vehicle_dreamer/m8c_d7_slow_two_timescale_20260810"
    gate_output = ROOT / "outputs/vehicle_dreamer/m8c_d6_d7_slow_two_timescale_gate_20260810"
    for directory in (d6_output, d7_output, gate_output):
        reset_output_dir(directory)
        directory.mkdir(parents=True, exist_ok=True)
    common = {
        "config_path": ROOT / "configs/vehicle_dreamer.yaml",
        "world_model_checkpoint": DEFAULT_WORLD_MODEL,
        "parent_actor_optimizer_checkpoint": None,
        "actor_learning_rate_override": 1.0e-6,
        "critic_learning_rate_override": 3.0e-6,
    }
    d6 = run_vehicle_support_actor_critic_stage(
        stage_name="D6",
        max_updates=100,
        record_steps=D6_LOCAL_RECORD_STEPS,
        input_checkpoint=(
            ROOT
            / "outputs/vehicle_dreamer/m8c_d5b_value_support_slow_value_ema_smoke/final_checkpoint"
        ),
        output_dir=d6_output,
        gate_output_dir=gate_output,
        reset_actor_optimizer=True,
        **common,
    )
    d7 = None
    if d6["gate"]["d6_pass"]:
        d7 = run_vehicle_support_actor_critic_stage(
            stage_name="D7",
            max_updates=500,
            record_steps=D7_LOCAL_RECORD_STEPS,
            input_checkpoint=d6_output / "final_checkpoint",
            output_dir=d7_output,
            gate_output_dir=gate_output,
            reset_actor_optimizer=False,
            **common,
        )
    else:
        (gate_output / "d7_gate.json").write_text(
            json.dumps(
                {"d7_pass": False, "skipped": True, "reason": "D6 failed."},
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    write_final_gate(gate_output, d6_manifest=d6, d7_manifest=d7)
    print(
        json.dumps(
            {
                "d6_pass": bool(d6["gate"]["d6_pass"]),
                "d7_pass": bool(d7 and d7["gate"]["d7_pass"]),
                "ready_for_M8_preflight": bool(
                    d6["gate"]["d6_pass"] and d7 and d7["gate"]["d7_pass"]
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
