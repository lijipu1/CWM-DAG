from pathlib import Path

from src.evaluation.hierarchical_architecture_audit import generate_hierarchical_architecture_audit
from train import PROJECT_ROOT, run_architecture_status


def test_hierarchical_audit_does_not_claim_untrained_models_ready(tmp_path: Path) -> None:
    status = run_architecture_status(
        PROJECT_ROOT / "configs/hierarchical_dreamer.yaml", tmp_path / "status"
    )
    result = generate_hierarchical_architecture_audit(
        project_root=PROJECT_ROOT, status=status, output_dir=tmp_path / "audit"
    )
    assert result["sumo_online_started"] is False
    assert result["sumo_shadow_started"] is False
    assert result["gates"]["ready_for_sumo_shadow"] is False
    assert result["roadside_world_model_single_batch"]["approved_for_downstream"] is False
    report = Path(result["report_path"]).read_text(encoding="utf-8")
    assert "不是一套已经训练完成" in report
    assert "候选相位反事实监督缺失" in report
