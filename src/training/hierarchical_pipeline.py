from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class PipelineStage:
    stage_id: str
    status: str
    dependencies: tuple[str, ...]
    command: str | None
    reason: str


def build_pipeline_status(
    *, project_root: Path, architecture_status: Mapping[str, Any], output_dir: Path
) -> dict[str, Any]:
    modules = architecture_status["modules"]
    stages = (
        PipelineStage("m7_5_rule_authority", "PASS", (), None, "Frozen formal baseline and legal authority."),
        PipelineStage(
            "roadside_replay_v1",
            "PASS" if modules["roadside_replay"]["status"] == "READY" else "BLOCKED",
            ("m7_5_rule_authority",),
            "conda run -n hdv-dreamer311 python scripts/67_build_roadside_replay.py",
            "Offline Replay from train seeds 7/13/21 and seed42 validation.",
        ),
        PipelineStage(
            "roadside_world_model_interface",
            "PASS" if modules["roadside_world_model_interface"]["status"] == "INTERFACE_PASS" else "BLOCKED",
            ("roadside_replay_v1",),
            "conda run -n hdv-dreamer311 python scripts/68_test_roadside_world_model.py --updates 1",
            "Official JAX DreamerV3 Encoder/RSSM/Decoder interface only.",
        ),
        PipelineStage(
            "roadside_world_model_full_offline",
            "PASS" if modules["roadside_world_model"]["status"] == "TRAINED_READY" else "BLOCKED",
            ("roadside_world_model_interface",),
            None,
            modules["roadside_world_model"].get("reason", "Reviewed full-offline checkpoint required."),
        ),
        PipelineStage(
            "roadside_posterior_latents",
            "PASS" if modules["roadside_posterior_latents"]["status"] == "READY" else "BLOCKED",
            ("roadside_world_model_full_offline",),
            "conda run -n hdv-dreamer311 python scripts/69_export_roadside_latents.py --checkpoint <approved_checkpoint>",
            "Exporter rejects non-approved interface checkpoints.",
        ),
        PipelineStage(
            "candidate_phase_counterfactual_data",
            "PASS" if modules["candidate_phase_counterfactual_data"]["status"] == "READY" else "BLOCKED",
            ("roadside_posterior_latents",),
            "conda run -n hdv-dreamer311 python scripts/80_generate_candidate_phase_branch_dataset.py",
            modules["candidate_phase_counterfactual_data"].get(
                "reason", "Unchosen candidates require reviewed SUMO branch data."
            ),
        ),
        PipelineStage(
            "roadside_diffusion",
            "PASS" if modules["roadside_diffusion"]["status"] == "TRAINED_READY" else "BLOCKED",
            ("candidate_phase_counterfactual_data",),
            "conda run -n hdv-dreamer311 python train.py --mode train_diffusion --dataset outputs/hierarchical_dreamer/roadside_diffusion_counterfactual_v1 --output-dir <run_dir>",
            modules["roadside_diffusion"].get(
                "reason", "Independent collision calibration and control approval are required."
            ),
        ),
        PipelineStage(
            "roadside_actor_critic",
            "PASS" if modules["roadside_actor_critic"]["status"] == "TRAINED_READY" else "BLOCKED",
            ("roadside_world_model_full_offline", "roadside_diffusion"),
            "conda run -n hdv-dreamer311 python train.py --mode train_roadside_actor --output-dir <run_dir>",
            modules["roadside_actor_critic"].get(
                "reason", "A 100-episode shadow safety gate and control approval are required."
            ),
        ),
        PipelineStage(
            "vehicle_actor_critic_d6",
            "PASS" if modules["vehicle_actor_critic"]["status"] == "READY" else "BLOCKED",
            ("m7_5_rule_authority",),
            None,
            modules["vehicle_actor_critic"].get(
                "reason", "Controlled D6 and D7 gates are required."
            ),
        ),
        PipelineStage(
            "sumo_read_only_shadow",
            "PASS" if architecture_status.get("shadow_gate_passed") else "BLOCKED",
            ("roadside_actor_critic", "vehicle_actor_critic_d6"),
            "python scripts/92_run_hierarchical_shadow.py --episodes 100",
            "100 independent read-only episodes with actual model inference are required.",
        ),
        PipelineStage(
            "sumo_online_canary",
            "PASS" if architecture_status.get("online_canary_gate_passed") else "BLOCKED",
            ("sumo_read_only_shadow",),
            "python scripts/93_run_hierarchical_online_canary.py --episodes 20",
            "Hard-gated online execution must retain zero collisions, deadlocks, illegal actions, and model errors.",
        ),
        PipelineStage(
            "stage4_vlm_semantic",
            "PASS" if architecture_status.get("stage4_vlm_semantic_passed") else "BLOCKED",
            ("sumo_online_canary",),
            "python scripts/94_run_stage4_longtail.py --provider openai_compatible <gated arguments>",
            "Long-tail VLM evaluation requires zero pre-event false positives and exact active-hazard classification.",
        ),
    )
    payload = {
        "schema_version": "hierarchical_pipeline_gate_v1",
        "stages": [asdict(stage) for stage in stages],
        "next_parallel_actions": [
            stage.stage_id for stage in stages if stage.status != "PASS"
        ],
        "ready_for_sumo_shadow": bool(architecture_status.get("ready_for_sumo_shadow")),
        "ready_for_sumo_online": bool(architecture_status.get("ready_for_sumo_online")),
        "seed100_access_count": 0,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pipeline_status.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return payload


def require_pipeline_stage(payload: Mapping[str, Any], stage_id: str) -> None:
    stages = {stage["stage_id"]: stage for stage in payload["stages"]}
    if stage_id not in stages:
        raise KeyError(f"Unknown hierarchical pipeline stage: {stage_id}")
    stage = stages[stage_id]
    if stage["status"] != "PASS":
        raise RuntimeError(f"Pipeline stage {stage_id} is blocked: {stage['reason']}")
