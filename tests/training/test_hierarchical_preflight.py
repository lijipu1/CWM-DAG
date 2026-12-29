from __future__ import annotations

from pathlib import Path

from train import PROJECT_ROOT, run_architecture_status, run_preflight


def test_preflight_checks_frozen_m7_inputs_without_starting_sumo(tmp_path: Path) -> None:
    result = run_preflight(PROJECT_ROOT / "configs" / "hierarchical_dreamer.yaml", tmp_path)
    assert result["map_unchanged"]
    assert result["m7_hash_mismatch_count"] == 0
    assert result["sumo_started"] is False
    assert result["online_control_started"] is False
    assert result["seed100_access_count"] == 0


def test_architecture_status_uses_current_reviewed_artifacts(tmp_path: Path) -> None:
    result = run_architecture_status(PROJECT_ROOT / "configs" / "hierarchical_dreamer.yaml", tmp_path)
    assert result["modules"]["m7_5_rule_authority"]["status"] == "READY"
    assert result["modules"]["roadside_replay"]["status"] == "READY"
    assert result["modules"]["roadside_world_model_interface"]["status"] == "INTERFACE_PASS"
    assert result["modules"]["roadside_world_model"]["status"] == "TRAINED_READY"
    assert result["modules"]["roadside_posterior_latents"]["status"] == "READY"
    assert result["modules"]["candidate_phase_counterfactual_data"]["status"] == "READY"
    assert result["modules"]["roadside_diffusion_dataset"]["status"] == "READY"
    assert result["modules"]["roadside_diffusion"]["status"] == "TRAINED_READY"
    assert result["modules"]["roadside_actor_critic"]["status"] == "TRAINED_READY"
    assert result["modules"]["vehicle_actor_critic"]["status"] == "READY"
    assert result["ready_for_sumo_shadow"] is True
    assert result["ready_for_sumo_online"] is True
    assert result["retraining_required"] is False
    assert result["stage4_vlm_semantic_passed"] is True
    assert result["seed100_access_count"] == 0
