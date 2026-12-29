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


D6_OUTPUT = ROOT / "outputs/vehicle_dreamer/m8c_d6_two_timescale_20260810"
D7_OUTPUT = ROOT / "outputs/vehicle_dreamer/m8c_d7_two_timescale_20260810"
GATE_OUTPUT = ROOT / "outputs/vehicle_dreamer/m8c_d6_d7_two_timescale_gate_20260810"
D5B_CHECKPOINT = (
    ROOT
    / "outputs/vehicle_dreamer/m8c_d5b_value_support_slow_value_ema_smoke/final_checkpoint"
)


def main() -> None:
    for directory in (D6_OUTPUT, D7_OUTPUT, GATE_OUTPUT):
        reset_output_dir(directory)
        directory.mkdir(parents=True, exist_ok=True)
    common = {
        "config_path": ROOT / "configs/vehicle_dreamer.yaml",
        "world_model_checkpoint": DEFAULT_WORLD_MODEL,
        "parent_actor_optimizer_checkpoint": None,
        "actor_learning_rate_override": 3.0e-6,
        "critic_learning_rate_override": 3.0e-5,
    }
    d6 = run_vehicle_support_actor_critic_stage(
        stage_name="D6",
        max_updates=100,
        record_steps=D6_LOCAL_RECORD_STEPS,
        input_checkpoint=D5B_CHECKPOINT,
        output_dir=D6_OUTPUT,
        gate_output_dir=GATE_OUTPUT,
        reset_actor_optimizer=True,
        **common,
    )
    d7 = None
    if d6["gate"]["d6_pass"]:
        d7 = run_vehicle_support_actor_critic_stage(
            stage_name="D7",
            max_updates=500,
            record_steps=D7_LOCAL_RECORD_STEPS,
            input_checkpoint=D6_OUTPUT / "final_checkpoint",
            output_dir=D7_OUTPUT,
            gate_output_dir=GATE_OUTPUT,
            reset_actor_optimizer=False,
            **common,
        )
    else:
        (GATE_OUTPUT / "d7_gate.json").write_text(
            json.dumps(
                {"d7_pass": False, "skipped": True, "reason": "D6 failed."},
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    write_final_gate(GATE_OUTPUT, d6_manifest=d6, d7_manifest=d7)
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
