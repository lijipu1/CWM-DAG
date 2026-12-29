from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from src.evaluation.rule_baseline_gui import (
    CONTROLLED_ICV_COLOR,
    CONFLICT_COLOR,
    CONFLICT_LINK_COLOR,
    CONFLICT_LINK_WIDTH,
    CONFLICT_MARKER_COLOR,
    HDV_COLOR,
    ICV_COLOR,
    color_runtime_vehicles,
    compare_summaries,
    current_hierarchical_controlled_icv_ids,
    current_rule_conflict_pairs,
    current_rule_conflict_vehicle_ids,
    formal_config_path,
    prepare_gui_scenario,
    scenario_label,
    traci_command,
    update_conflict_pair_overlays,
)
from src.traffic.config import load_traffic_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_gui_scenario_reuses_medium_50_seed7_formal_inputs() -> None:
    output_dir = PROJECT_ROOT / "outputs" / "rule_baseline_gui" / "test_medium_50_seed7"
    prepared = prepare_gui_scenario(
        project_root=PROJECT_ROOT,
        traffic="medium",
        icv_penetration=0.5,
        seed=7,
        output_dir=output_dir,
    )
    manifest = prepared["manifest"]
    assert manifest["formal_config"] == "configs/experiments/rule_formal_medium_50_seed7.yaml"
    assert manifest["route_hash_matches_formal"] is True
    assert manifest["formal_outputs_not_overwritten"] is True
    formal = load_traffic_config(formal_config_path(PROJECT_ROOT, "medium", 0.5, 7), PROJECT_ROOT)
    assert manifest["network_reused"] == str(formal.path("net_file").relative_to(PROJECT_ROOT))
    assert manifest["movement_map_reused"] == str(formal.path("movement_map").relative_to(PROJECT_ROOT))
    assert manifest["rl_components_loaded"] is False


def test_formal_config_still_uses_libsumo_backend() -> None:
    path = formal_config_path(PROJECT_ROOT, "medium", 0.5, 7)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw["run_type"] == "formal_rule_baseline"
    assert raw["sumo"]["backend"] == "libsumo"
    assert raw["paths"]["output_dir"].startswith("outputs/rule_baseline_formal/")


def test_traci_command_uses_sumo_gui_and_delay_when_gui_enabled() -> None:
    output_dir = PROJECT_ROOT / "outputs" / "rule_baseline_gui" / "test_command"
    config = load_traffic_config(PROJECT_ROOT / "configs/experiments/rule_formal_medium_50_seed7.yaml", PROJECT_ROOT)
    command = traci_command(
        config=config,
        output_dir=output_dir,
        duration=120,
        gui=True,
        gui_delay_ms=100,
        sumo_binary=Path("/opt/sumo/bin/sumo-gui"),
    )
    assert command[0].endswith("sumo-gui")
    assert "--start" in command
    assert "--quit-on-end" in command
    assert command[command.index("--delay") + 1] == "100"
    assert command[command.index("-e") + 1] == "120.0"


def test_traci_command_uses_headless_sumo_when_gui_disabled() -> None:
    output_dir = PROJECT_ROOT / "outputs" / "rule_baseline_gui" / "test_command_headless"
    config = load_traffic_config(PROJECT_ROOT / "configs/experiments/rule_formal_medium_50_seed7.yaml", PROJECT_ROOT)
    command = traci_command(
        config=config,
        output_dir=output_dir,
        duration=20,
        gui=False,
        gui_delay_ms=0,
        sumo_binary=Path("/opt/sumo/bin/sumo"),
    )
    assert command[0].endswith("sumo")
    assert "--start" not in command
    assert "--delay" not in command


def test_gui_colors_are_runtime_only_and_distinct() -> None:
    assert ICV_COLOR != HDV_COLOR
    assert CONTROLLED_ICV_COLOR not in {ICV_COLOR, HDV_COLOR}
    assert CONFLICT_COLOR not in {ICV_COLOR, HDV_COLOR}
    config = load_traffic_config(PROJECT_ROOT / "configs/experiments/rule_formal_medium_50_seed7.yaml", PROJECT_ROOT)
    assert "color" not in config.vehicle_types["ICV"]
    assert "color" not in config.vehicle_types["HDV"]


def test_runtime_vehicle_colors_restore_after_conflict_clears() -> None:
    fake_traci = SimpleNamespace(vehicle=SimpleNamespace(colors={}))
    fake_traci.vehicle.setColor = lambda vehicle_id, color: fake_traci.vehicle.colors.__setitem__(vehicle_id, color)
    states = [
        SimpleNamespace(vehicle_id="icv_1", vehicle_type="ICV"),
        SimpleNamespace(vehicle_id="hdv_1", vehicle_type="HDV"),
        SimpleNamespace(vehicle_id="icv_2", vehicle_type="ICV"),
    ]
    vehicle_colors: dict[str, tuple[int, int, int, int]] = {}

    color_runtime_vehicles(fake_traci, states, {"icv_1", "hdv_1"}, vehicle_colors)
    assert fake_traci.vehicle.colors["icv_1"] == CONFLICT_COLOR
    assert fake_traci.vehicle.colors["hdv_1"] == CONFLICT_COLOR
    assert fake_traci.vehicle.colors["icv_2"] == ICV_COLOR

    color_runtime_vehicles(fake_traci, states, set(), vehicle_colors)
    assert fake_traci.vehicle.colors["icv_1"] == ICV_COLOR
    assert fake_traci.vehicle.colors["hdv_1"] == HDV_COLOR
    assert fake_traci.vehicle.colors["icv_2"] == ICV_COLOR


def test_hierarchical_control_color_has_priority_for_icv() -> None:
    fake_traci = SimpleNamespace(vehicle=SimpleNamespace(colors={}))
    fake_traci.vehicle.setColor = lambda vehicle_id, color: fake_traci.vehicle.colors.__setitem__(vehicle_id, color)
    states = [
        SimpleNamespace(vehicle_id="icv_model", vehicle_type="ICV"),
        SimpleNamespace(vehicle_id="icv_free", vehicle_type="ICV"),
        SimpleNamespace(vehicle_id="hdv_rule", vehicle_type="HDV"),
    ]

    color_runtime_vehicles(
        fake_traci,
        states,
        {"icv_model"},
        {},
        controlled_icv_ids={"icv_model"},
    )

    assert fake_traci.vehicle.colors["icv_model"] == CONTROLLED_ICV_COLOR
    assert fake_traci.vehicle.colors["icv_free"] == ICV_COLOR
    assert fake_traci.vehicle.colors["hdv_rule"] == HDV_COLOR

    color_runtime_vehicles(
        fake_traci,
        states,
        {"icv_free", "hdv_rule"},
        {},
        controlled_icv_ids=set(),
    )
    assert fake_traci.vehicle.colors["icv_free"] == ICV_COLOR
    assert fake_traci.vehicle.colors["hdv_rule"] == CONFLICT_COLOR


def test_hierarchical_controlled_ids_include_dreamer_and_roadside_grants() -> None:
    controller = SimpleNamespace(
        _current_control_rows=[
            {"vehicle_id": "dreamer", "control_mode": "DREAMER_ENTER", "grant_valid": False},
            {"vehicle_id": "granted_wait", "control_mode": "SUMO_WAIT", "grant_valid": True},
            {"vehicle_id": "roadside_wait", "control_mode": "SUMO_WAIT", "grant_valid": False},
            {"vehicle_id": "native", "control_mode": "SUMO_NATIVE", "grant_valid": False},
        ]
    )

    assert current_hierarchical_controlled_icv_ids(controller) == {
        "dreamer",
        "granted_wait",
        "roadside_wait",
    }


def test_controlled_ids_include_icvs_in_active_dreamer_joint_plan() -> None:
    controller = SimpleNamespace(
        _current_control_rows=[],
        current_joint_action=SimpleNamespace(
            source="dreamerv3_rs_joint_continuous_actor_hard_projected"
        ),
        current_joint_plan=SimpleNamespace(
            passages=(SimpleNamespace(vehicle_id="planned_icv"),)
        ),
    )

    assert current_hierarchical_controlled_icv_ids(controller) == {"planned_icv"}


def test_controlled_ids_include_icvs_in_active_v26_residual_plan() -> None:
    controller = SimpleNamespace(
        _current_control_rows=[],
        current_joint_action=SimpleNamespace(
            source="v26_efss_residual_execution_adapter"
        ),
        current_joint_plan=SimpleNamespace(
            passages=(SimpleNamespace(vehicle_id="planned_icv"),)
        ),
    )

    assert current_hierarchical_controlled_icv_ids(controller) == {"planned_icv"}


def test_current_rule_conflict_vehicle_ids_uses_active_rule_decisions_only() -> None:
    controller = SimpleNamespace(
        _current_hdv_decision_rows=[
            {
                "vehicle_id": "hdv_follow",
                "reason_code": "leader_constraint",
                "conflicting_vehicle_ids": json.dumps(["hdv_leader"]),
            },
            {
                "vehicle_id": "hdv_conflict",
                "reason_code": "higher_priority_conflict_vehicle",
                "conflicting_vehicle_ids": json.dumps(["hdv_priority"]),
            },
        ],
        rows={
            "safety_decisions": [
                {
                    "simulation_time": 9.8,
                    "vehicle_id": "stale_icv",
                    "conflicting_vehicle_ids": json.dumps(["stale_other"]),
                },
                {
                    "simulation_time": 10.0,
                    "vehicle_id": "icv_conflict",
                    "conflicting_vehicle_ids": ["hdv_conflict"],
                },
            ]
        },
    )

    conflict_ids = current_rule_conflict_vehicle_ids(controller, 10.0)
    assert conflict_ids == {"hdv_conflict", "hdv_priority", "icv_conflict"}
    assert current_rule_conflict_pairs(controller, 10.0) == {
        ("hdv_conflict", "hdv_priority"),
        ("hdv_conflict", "icv_conflict"),
    }


def test_conflict_pair_overlays_add_update_and_remove_runtime_only() -> None:
    class FakePolygon:
        def __init__(self) -> None:
            self.items = {}
            self.removed = []

        def add(self, polygonID, shape, color, fill=False, polygonType="", layer=0, lineWidth=1):
            self.items[polygonID] = {
                "shape": shape,
                "color": color,
                "fill": fill,
                "polygonType": polygonType,
                "layer": layer,
                "lineWidth": lineWidth,
            }

        def setShape(self, polygonID, shape):
            self.items[polygonID]["shape"] = shape

        def setColor(self, polygonID, color):
            self.items[polygonID]["color"] = color

        def remove(self, polygonID, layer=0):
            self.removed.append((polygonID, layer))
            self.items.pop(polygonID, None)

    class FakePoi:
        def __init__(self) -> None:
            self.items = {}
            self.removed = []

        def add(self, poiID, x, y, color, poiType="", layer=0, imgFile="", width=1, height=1, angle=0, icon=""):
            self.items[poiID] = {
                "x": x,
                "y": y,
                "color": color,
                "poiType": poiType,
                "layer": layer,
                "width": width,
                "height": height,
                "icon": icon,
            }

        def setPosition(self, poiID, x, y):
            self.items[poiID]["x"] = x
            self.items[poiID]["y"] = y

        def setColor(self, poiID, color):
            self.items[poiID]["color"] = color

        def remove(self, poiID, layer=0):
            self.removed.append((poiID, layer))
            self.items.pop(poiID, None)

    fake_traci = SimpleNamespace(polygon=FakePolygon(), poi=FakePoi())
    states = [
        SimpleNamespace(vehicle_id="icv_1", vehicle_type="ICV", x=0.0, y=0.0),
        SimpleNamespace(vehicle_id="hdv_1", vehicle_type="HDV", x=10.0, y=4.0),
    ]
    active_overlays: set[str] = set()

    update_conflict_pair_overlays(fake_traci, states, {("icv_1", "hdv_1")}, active_overlays)
    line_id = "m75_conflict_line__hdv_1__icv_1"
    marker_id = "m75_conflict_marker__hdv_1__icv_1"
    assert active_overlays == {"hdv_1__icv_1"}
    assert fake_traci.polygon.items[line_id]["shape"] == [(0.0, 0.0), (10.0, 4.0)]
    assert fake_traci.polygon.items[line_id]["color"] == CONFLICT_LINK_COLOR
    assert fake_traci.polygon.items[line_id]["lineWidth"] == CONFLICT_LINK_WIDTH
    assert fake_traci.poi.items[marker_id]["x"] == 5.0
    assert fake_traci.poi.items[marker_id]["y"] == 2.0
    assert fake_traci.poi.items[marker_id]["color"] == CONFLICT_MARKER_COLOR
    assert fake_traci.poi.items[marker_id]["icon"] == ""

    moved_states = [
        SimpleNamespace(vehicle_id="icv_1", vehicle_type="ICV", x=2.0, y=2.0),
        SimpleNamespace(vehicle_id="hdv_1", vehicle_type="HDV", x=12.0, y=6.0),
    ]
    update_conflict_pair_overlays(fake_traci, moved_states, {("icv_1", "hdv_1")}, active_overlays)
    assert fake_traci.polygon.items[line_id]["shape"] == [(2.0, 2.0), (12.0, 6.0)]
    assert fake_traci.poi.items[marker_id]["x"] == 7.0
    assert fake_traci.poi.items[marker_id]["y"] == 4.0

    update_conflict_pair_overlays(fake_traci, moved_states, set(), active_overlays)
    assert active_overlays == set()
    assert line_id not in fake_traci.polygon.items
    assert marker_id not in fake_traci.poi.items


def test_scenario_label_uses_requested_condition() -> None:
    assert scenario_label("medium", 0.5, 7) == "medium_50_seed7"
    assert scenario_label("high", 0.8, 100) == "high_80_seed100"


def test_gui_module_does_not_reference_rl_components() -> None:
    text = (PROJECT_ROOT / "src/evaluation/rule_baseline_gui.py").read_text(encoding="utf-8").lower()
    blocked_terms = ("dreamer", "world_model", "actorcritic", "actor_critic", "valuestack", "value_stack")
    assert all(term not in text for term in blocked_terms)


def test_consistency_check_schema_when_generated() -> None:
    path = PROJECT_ROOT / "outputs" / "rule_baseline_gui" / "medium_50_seed7" / "consistency_check.json"
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "all_checked_metrics_match" in data
    assert "differences" in data
    assert "hard_errors" in data


def test_compare_summaries_detects_no_difference_for_identical_summary(tmp_path: Path) -> None:
    summary = {
        "duration": 20,
        "generated_vehicle_count": 10,
        "departed_vehicle_count": 5,
        "arrived_vehicle_count": 2,
        "collision_count": 0,
        "teleport_count": 0,
        "deadlock_count": 0,
        "grant_issued_count": 1,
        "grant_consumed_count": 1,
        "grant_expired_count": 0,
        "wait_to_enter_count": 1,
        "enter_to_wait_count": 0,
        "hdv_action_counts": {"PROCEED": 1},
        "icv_control_mode_counts": {"SUMO_WAIT": 1},
    }
    (tmp_path / "left").mkdir()
    (tmp_path / "right").mkdir()
    (tmp_path / "left" / "vehroute.xml").write_text("<routes />", encoding="utf-8")
    (tmp_path / "right" / "vehroute.xml").write_text("<routes />", encoding="utf-8")
    result = compare_summaries(summary, dict(summary), tmp_path / "left", tmp_path / "right")
    assert result["all_checked_metrics_match"] is True
    assert result["hard_errors"]["count_mismatch"] == 0
