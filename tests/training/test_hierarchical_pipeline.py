from pathlib import Path

from src.training.hierarchical_pipeline import build_pipeline_status, require_pipeline_stage
from train import PROJECT_ROOT, run_architecture_status


def test_pipeline_reflects_approved_models_and_runtime_gates(tmp_path: Path) -> None:
    status = run_architecture_status(
        PROJECT_ROOT / "configs/hierarchical_dreamer.yaml", tmp_path / "status"
    )
    pipeline = build_pipeline_status(
        project_root=PROJECT_ROOT,
        architecture_status=status,
        output_dir=tmp_path / "pipeline",
    )
    stages = {item["stage_id"]: item for item in pipeline["stages"]}
    assert stages["roadside_replay_v1"]["status"] == "PASS"
    assert stages["roadside_world_model_interface"]["status"] == "PASS"
    assert stages["roadside_world_model_full_offline"]["status"] == "PASS"
    assert stages["candidate_phase_counterfactual_data"]["status"] == "PASS"
    assert stages["roadside_diffusion"]["status"] == "PASS"
    assert stages["roadside_actor_critic"]["status"] == "PASS"
    assert stages["vehicle_actor_critic_d6"]["status"] == "PASS"
    assert stages["sumo_read_only_shadow"]["status"] == "PASS"
    assert stages["sumo_online_canary"]["status"] == "PASS"
    assert stages["stage4_vlm_semantic"]["status"] == "PASS"
    assert pipeline["ready_for_sumo_shadow"] is True
    assert pipeline["ready_for_sumo_online"] is True


def test_current_pipeline_stages_can_be_explicitly_entered(tmp_path: Path) -> None:
    status = run_architecture_status(
        PROJECT_ROOT / "configs/hierarchical_dreamer.yaml", tmp_path / "status"
    )
    pipeline = build_pipeline_status(
        project_root=PROJECT_ROOT,
        architecture_status=status,
        output_dir=tmp_path / "pipeline",
    )
    require_pipeline_stage(pipeline, "roadside_replay_v1")
    require_pipeline_stage(pipeline, "roadside_diffusion")
    require_pipeline_stage(pipeline, "stage4_vlm_semantic")
