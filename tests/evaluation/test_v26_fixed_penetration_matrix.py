from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/160_run_v26_fixed_penetration_paired_matrix.py"
SPEC = importlib.util.spec_from_file_location("v26_fixed_penetration_matrix", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_paired_base_preserves_v38_observation_and_spawn_contract(
    tmp_path: Path,
) -> None:
    output = tmp_path / "paired.yaml"
    MODULE._write_v26_base(
        source=ROOT / "configs/curriculum/v26_stage_3_dense_10_seed7.yaml",
        output=output,
        stage_id=5,
        penetration=0.4,
    )

    raw = yaml.safe_load(output.read_text(encoding="utf-8"))
    overrides = raw["rule_baseline"]["overrides"]
    assert raw["icv_penetration"] == 0.4
    assert raw["route_generation"]["spawn_distance_to_stop_line"] == 150.0
    assert raw["surrogate_safety"]["range_m"] == 100.0
    assert overrides["request"]["control_zone_distance"] == 100.0
    assert overrides["coordination"]["joint_curriculum_stage_id"] == 5
    assert (
        overrides["coordination"]["joint_control_semantics"]
        == MODULE.V26_CONTROL_SEMANTICS
    )


def test_custom_stage_gate_preserves_stage_traffic_level(tmp_path: Path) -> None:
    output = tmp_path / "stage1.yaml"
    MODULE._write_v26_base(
        source=ROOT / "configs/curriculum/v26_stage_1_sparse_10_seed7.yaml",
        output=output,
        stage_id=1,
        penetration=0.1,
    )

    raw = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert raw["traffic_level"] == "sparse"
    assert raw["target_vehicles_per_hour"] == 400
