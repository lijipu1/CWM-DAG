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
    context_warmup = ROOT / "outputs/vehicle_dreamer/roadside_film_context_only_20260810"
    d6_output = ROOT / "outputs/vehicle_dreamer/roadside_conditioned_d6_20260810"
    d7_output = ROOT / "outputs/vehicle_dreamer/roadside_conditioned_d7_20260810"
    warmup_gate = ROOT / "outputs/vehicle_dreamer/roadside_film_context_only_gate_20260810"
    final_gate = ROOT / "outputs/vehicle_dreamer/roadside_conditioned_d6_d7_gate_20260810"
    for directory in (context_warmup, d6_output, d7_output, warmup_gate, final_gate):
        reset_output_dir(directory)
        directory.mkdir(parents=True, exist_ok=True)
    dataset = ROOT / "outputs/hierarchical_dreamer/vehicle_roadside_joint_latents_v1_20260810"
    context_encoder = (
        ROOT / "outputs/vehicle_dreamer/roadside_context_encoder_balanced_v1_20260810/best_checkpoint"
    )
    common = {
        "config_path": ROOT / "configs/vehicle_dreamer.yaml",
        "world_model_checkpoint": DEFAULT_WORLD_MODEL,
        "parent_actor_optimizer_checkpoint": None,
        "roadside_context_dataset": dataset,
    }
    warmup = run_vehicle_support_actor_critic_stage(
        stage_name="D6",
        max_updates=100,
        record_steps=D6_LOCAL_RECORD_STEPS,
        input_checkpoint=(
            ROOT / "outputs/vehicle_dreamer/m8c_d7_slow_two_timescale_20260810/final_checkpoint"
        ),
        output_dir=context_warmup,
        gate_output_dir=warmup_gate,
        reset_actor_optimizer=True,
        update_tactical_actor=False,
        update_motion_actor=False,
        update_context_conditioning=True,
        update_value=False,
        context_encoder_checkpoint=context_encoder,
        actor_learning_rate_override=1.0e-5,
        critic_learning_rate_override=3.0e-6,
        **common,
    )
    d6 = run_vehicle_support_actor_critic_stage(
        stage_name="D6",
        max_updates=100,
        record_steps=D6_LOCAL_RECORD_STEPS,
        input_checkpoint=context_warmup / "final_checkpoint",
        output_dir=d6_output,
        gate_output_dir=final_gate,
        reset_actor_optimizer=False,
        update_tactical_actor=True,
        update_motion_actor=True,
        update_context_conditioning=True,
        update_value=True,
        actor_learning_rate_override=1.0e-6,
        critic_learning_rate_override=3.0e-6,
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
            gate_output_dir=final_gate,
            reset_actor_optimizer=False,
            update_tactical_actor=True,
            update_motion_actor=True,
            update_context_conditioning=True,
            update_value=True,
            actor_learning_rate_override=1.0e-6,
            critic_learning_rate_override=3.0e-6,
            **common,
        )
    else:
        (final_gate / "d7_gate.json").write_text(
            json.dumps(
                {"d7_pass": False, "skipped": True, "reason": "Conditioned D6 failed."},
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    write_final_gate(final_gate, d6_manifest=d6, d7_manifest=d7)
    result = {
        "context_warmup_completed": warmup["updates_completed"] == 100,
        "context_warmup_hard_errors_zero": warmup["all_hard_errors_zero"],
        "d6_pass": bool(d6["gate"]["d6_pass"]),
        "d7_pass": bool(d7 and d7["gate"]["d7_pass"]),
        "roadside_latent_conditioned": bool(
            d6["roadside_latent_conditioned"]
            and d7
            and d7["roadside_latent_conditioned"]
        ),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
