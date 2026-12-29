from __future__ import annotations

from pathlib import Path

from src.env.sumo_options import (
    surrogate_safety_options,
    surrogate_safety_thresholds,
)
from src.evaluation.paired_penetration import (
    _control_relevant_overlap_count,
    _paired_counterfactual_safety_attribution,
    _paired_safety_critical_count,
    _paired_icv_control_start_times,
    _safety_contract_matches,
    aggregate_paired_matrix,
)
from src.evaluation.surrogate_safety import (
    GeometryPETCalculator,
    summarize_geometry_validated_ssm,
    summarize_sumo_ssm,
)


def test_sumo_ssm_parser_merges_symmetric_duplicate_encounters(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ssm.xml"
    path.write_text(
        """<?xml version="1.0"?>
<SSMLog>
  <conflict begin="10.0" end="12.0" ego="icv" foe="hdv">
    <minTTC value="1.2"/><maxDRAC value="3.4"/><PET value="0.9"/>
  </conflict>
  <conflict begin="10.1" end="12.1" ego="hdv" foe="icv">
    <minTTC value="1.1"/><maxDRAC value="3.2"/><PET value="1.0"/>
  </conflict>
</SSMLog>
""",
        encoding="utf-8",
    )

    summary = summarize_sumo_ssm(
        path, vehicle_types={"icv": "ICV", "hdv": "HDV"}
    )

    assert summary["raw_conflict_record_count"] == 2
    assert summary["unique_encounter_count"] == 1
    assert summary["critical_encounter_count"] == 1
    assert summary["icv_involved_critical_encounter_count"] == 1
    assert summary["minimum_ttc_seconds"] == 1.1
    assert summary["minimum_pet_seconds"] == 0.9
    assert summary["maximum_drac_mps2"] == 3.4
    encounter = summary["encounters"][0]
    assert encounter["minimum_ttc_time"] is None
    assert encounter["maximum_drac_type"] is None


def test_sumo_ssm_keeps_precontrol_drac_visible_but_out_of_teacher_gate(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ssm.xml"
    path.write_text(
        """<SSMLog><conflict begin="9.2" end="12" ego="icv" foe="hdv">
<maxDRAC time="9.2" type="10" value="3.4"/>
</conflict></SSMLog>""",
        encoding="utf-8",
    )

    summary = summarize_sumo_ssm(
        path,
        vehicle_types={"icv": "ICV", "hdv": "HDV"},
        icv_control_start_times={"icv": 10.0},
        control_effect_delay_seconds=0.2,
    )

    assert summary["icv_involved_critical_encounter_count"] == 1
    assert summary["icv_involved_precontrol_critical_encounter_count"] == 1
    assert summary["icv_involved_control_relevant_critical_encounter_count"] == 0
    assert summary["icv_involved_teacher_gate_critical_encounter_count"] == 0
    assert summary["encounters"][0]["maximum_drac_time"] == 9.2
    assert summary["encounters"][0]["maximum_drac_type"] == 10

    path.write_text(
        """<SSMLog><conflict begin="9.2" end="12" ego="icv" foe="hdv">
<maxDRAC time="10.2" type="10" value="3.4"/>
</conflict></SSMLog>""",
        encoding="utf-8",
    )
    controlled = summarize_sumo_ssm(
        path,
        vehicle_types={"icv": "ICV", "hdv": "HDV"},
        icv_control_start_times={"icv": 10.0},
        control_effect_delay_seconds=0.2,
    )

    assert controlled["icv_involved_precontrol_critical_encounter_count"] == 0
    assert controlled["icv_involved_control_relevant_critical_encounter_count"] == 1
    assert controlled["icv_involved_teacher_gate_critical_encounter_count"] == 1


def test_sumo_ssm_missing_control_start_remains_teacher_gate_failure(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ssm.xml"
    path.write_text(
        """<SSMLog><conflict begin="9" end="12" ego="icv" foe="hdv">
<maxDRAC time="9.2" type="10" value="3.4"/>
</conflict></SSMLog>""",
        encoding="utf-8",
    )

    summary = summarize_sumo_ssm(
        path,
        vehicle_types={"icv": "ICV", "hdv": "HDV"},
        icv_control_start_times={},
        control_effect_delay_seconds=0.2,
    )

    assert summary["icv_involved_unknown_relevance_critical_encounter_count"] == 1
    assert summary["icv_involved_teacher_gate_critical_encounter_count"] == 1


def test_complete_control_mapping_excludes_native_only_icv_from_control_gate(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ssm.xml"
    path.write_text(
        """<SSMLog><conflict begin="9" end="12" ego="icv" foe="hdv">
<maxDRAC time="9.2" type="10" value="3.4"/>
</conflict></SSMLog>""",
        encoding="utf-8",
    )

    summary = summarize_sumo_ssm(
        path,
        vehicle_types={"icv": "ICV", "hdv": "HDV"},
        icv_control_start_times={},
        control_effect_delay_seconds=0.2,
        icv_control_mapping_complete=True,
    )

    assert summary["icv_involved_native_uncontrolled_critical_encounter_count"] == 1
    assert summary["icv_involved_control_relevant_critical_encounter_count"] == 0
    assert summary["icv_involved_teacher_gate_critical_encounter_count"] == 0
    assert summary["critical_measure_control_relevance"][0]["classification"] == (
        "native_uncontrolled"
    )


def test_surrogate_safety_options_are_explicit_and_aligned(tmp_path: Path) -> None:
    config = {
        "surrogate_safety": {
            "enabled": True,
            "measures": ["TTC", "DRAC", "PET"],
            "thresholds": [3.0, 3.0, 2.0],
            "range_m": 50.0,
            "extra_time_seconds": 5.0,
        }
    }
    options = surrogate_safety_options(config, tmp_path)

    assert options[options.index("--device.ssm.measures") + 1] == "TTC DRAC PET"
    assert options[options.index("--device.ssm.thresholds") + 1] == "3 3 2"
    assert options[options.index("--device.ssm.file") + 1] == str(
        tmp_path / "ssm.xml"
    )
    assert surrogate_safety_thresholds(config) == {
        "TTC": 3.0,
        "DRAC": 3.0,
        "PET": 2.0,
    }


def test_paired_safety_contract_requires_shared_thresholds_and_time_window() -> None:
    safety = {
        "thresholds": {
            "critical_ttc_seconds": 3.0,
            "critical_pet_seconds": 2.0,
            "critical_drac_mps2": 3.0,
        },
        "time_window": {"begin": 60.0, "end": 660.0},
    }
    thresholds = {
        "critical_ttc_seconds": 3.0,
        "critical_pet_seconds": 2.0,
        "critical_drac_mps2": 3.0,
    }

    assert _safety_contract_matches(
        safety,
        thresholds=thresholds,
        time_window={"begin": 60.0, "end": 660.0},
    )
    assert not _safety_contract_matches(
        safety,
        thresholds={**thresholds, "critical_pet_seconds": 1.5},
        time_window={"begin": 60.0, "end": 660.0},
    )
    assert not _safety_contract_matches(
        safety,
        thresholds=thresholds,
        time_window={"begin": 0.0, "end": 840.0},
    )


def test_paired_control_start_uses_first_non_native_icv_command() -> None:
    starts = _paired_icv_control_start_times(
        (
            {
                "simulation_time": "10.0",
                "vehicle_id": "icv",
                "vehicle_type": "ICV",
                "control_mode": "SUMO_NATIVE",
            },
            {
                "simulation_time": "11.0",
                "vehicle_id": "icv",
                "vehicle_type": "ICV",
                "control_mode": "DREAMER_ENTER",
            },
            {
                "simulation_time": "9.0",
                "vehicle_id": "hdv",
                "vehicle_type": "HDV",
                "control_mode": "DREAMER_ENTER",
            },
        )
    )

    assert starts == {"icv": 11.0}


def test_paired_safety_excludes_added_event_when_icv_trajectory_is_unchanged(
    tmp_path: Path,
) -> None:
    native_dir = tmp_path / "native"
    controlled_dir = tmp_path / "controlled"
    native_dir.mkdir()
    controlled_dir.mkdir()
    trajectory = (
        "simulation_time,vehicle_id,edge_id,lane_id,lane_position,"
        "distance_to_stop_line,x,y,speed,acceleration,inside_target_junction\n"
        "10.2,icv,in,in_0,20,30,1,2,8,0,False\n"
        "10.4,icv,in,in_0,21.6,28.4,1,3.6,8,0,False\n"
    )
    for directory in (native_dir, controlled_dir):
        (directory / "vehicle_trajectory.csv").write_text(
            trajectory, encoding="utf-8"
        )
    native_safety = {
        "critical_encounter_count": 0,
        "icv_involved_critical_encounter_count": 0,
        "critical_measure_control_relevance": [],
    }
    controlled_safety = {
        "icv_involved_control_relevant_critical_encounter_count": 1,
        "critical_measure_control_relevance": [
            {
                "ego_id": "hdv",
                "foe_id": "icv",
                "measure": "DRAC",
                "measure_time": 10.4,
                "icv_ids": ["icv"],
                "icv_control_effect_times": {"icv": 10.2},
                "classification": "control_relevant",
            }
        ],
    }

    result = _paired_counterfactual_safety_attribution(
        native_dir=native_dir,
        controlled_dir=controlled_dir,
        native_safety=native_safety,
        controlled_safety=controlled_safety,
    )

    assert result["raw_controlled_count"] == 1
    assert result["counterfactually_unchanged_added_count"] == 1
    assert result["attributable_controlled_count"] == 0


def test_paired_safety_keeps_added_event_when_icv_trajectory_changed(
    tmp_path: Path,
) -> None:
    native_dir = tmp_path / "native"
    controlled_dir = tmp_path / "controlled"
    native_dir.mkdir()
    controlled_dir.mkdir()
    header = (
        "simulation_time,vehicle_id,edge_id,lane_id,lane_position,"
        "distance_to_stop_line,x,y,speed,acceleration,inside_target_junction\n"
    )
    (native_dir / "vehicle_trajectory.csv").write_text(
        header + "10.2,icv,in,in_0,20,30,1,2,8,0,False\n",
        encoding="utf-8",
    )
    (controlled_dir / "vehicle_trajectory.csv").write_text(
        header + "10.2,icv,in,in_0,20,30,1.1,2,8,0,False\n",
        encoding="utf-8",
    )
    event = {
        "ego_id": "hdv",
        "foe_id": "icv",
        "measure": "DRAC",
        "measure_time": 10.2,
        "icv_ids": ["icv"],
        "icv_control_effect_times": {"icv": 10.2},
        "classification": "control_relevant",
    }

    result = _paired_counterfactual_safety_attribution(
        native_dir=native_dir,
        controlled_dir=controlled_dir,
        native_safety={"critical_measure_control_relevance": []},
        controlled_safety={
            "icv_involved_control_relevant_critical_encounter_count": 1,
            "critical_measure_control_relevance": [event],
        },
    )

    assert result["counterfactually_unchanged_added_count"] == 0
    assert result["attributable_controlled_count"] == 1


def test_geometry_validation_replaces_broad_junction_pet(tmp_path: Path) -> None:
    ssm_path = tmp_path / "ssm.xml"
    trajectory_path = tmp_path / "trajectory.csv"
    movement_path = tmp_path / "movements.json"
    conflict_path = tmp_path / "conflicts.json"
    net_path = tmp_path / "net.xml"
    ssm_path.write_text(
        """<SSMLog><conflict begin="1" end="8" ego="a" foe="b">
<PET value="0.5"/></conflict></SSMLog>""",
        encoding="utf-8",
    )
    trajectory_path.write_text(
        "simulation_time,vehicle_id,movement_id,edge_id,lane_id,lane_position,distance_to_stop_line\n"
        "1,a,A,in_a,in_a_0,0,5\n2,a,A,:j_a,:j_a_0,1,\n"
        "3,a,A,:j_a,:j_a_0,11,\n4,a,A,out_a,out_a_0,5,\n"
        "5,b,B,in_b,in_b_0,0,5\n6,b,B,:j_b,:j_b_0,1,\n"
        "7,b,B,:j_b,:j_b_0,11,\n8,b,B,out_b,out_b_0,5,\n",
        encoding="utf-8",
    )
    movement_path.write_text(
        """{"movements":[
{"movement":"A","outgoing_edge":"out_a","connection_lanes":[
{"from_lane":"in_a_0","to_lane":"out_a_0","internal_lanes":[":j_a_0"]}]},
{"movement":"B","outgoing_edge":"out_b","connection_lanes":[
{"from_lane":"in_b_0","to_lane":"out_b_0","internal_lanes":[":j_b_0"]}]}
]}""",
        encoding="utf-8",
    )
    conflict_path.write_text(
        """{"matrix":{"A":{"B":{"conflict":true,"geometry_evidence":{
"crossing_points":[{"distance_from_stop_line_a_m":5,
"distance_from_stop_line_b_m":5,"incoming_lanes_a":["in_a_0"],
"incoming_lanes_b":["in_b_0"],"lane_a":":j_a_0","lane_b":":j_b_0"}],
"merge_points":[]}}}}}""",
        encoding="utf-8",
    )
    net_path.write_text(
        """<net><edge id=":j_a"><lane id=":j_a_0" length="20"/></edge>
<edge id=":j_b"><lane id=":j_b_0" length="20"/></edge></net>""",
        encoding="utf-8",
    )

    summary = summarize_geometry_validated_ssm(
        ssm_path,
        trajectory_path=trajectory_path,
        movement_map_path=movement_path,
        conflict_matrix_path=conflict_path,
        net_path=net_path,
        vehicle_types={"a": "ICV", "b": "HDV"},
        vehicle_lengths={"a": 5.0, "b": 5.0},
        vehicle_widths={"a": 1.8, "b": 1.8},
    )

    assert summary["raw_sumo_ssm"]["minimum_pet_seconds"] == 0.5
    assert summary["minimum_pet_seconds"] > 1.0
    assert summary["critical_pet_conflict_count"] == 0
    assert summary["geometry_validated_encounter_count"] == 1

    calculator = GeometryPETCalculator(
        movement_map={
            "movements": [
                {
                    "movement": "A",
                    "outgoing_edge": "out_a",
                    "connection_lanes": [
                        {
                            "from_lane": "in_a_0",
                            "to_lane": "out_a_0",
                            "internal_lanes": [":j_a_0"],
                        }
                    ],
                },
                {
                    "movement": "B",
                    "outgoing_edge": "out_b",
                    "connection_lanes": [
                        {
                            "from_lane": "in_b_0",
                            "to_lane": "out_b_0",
                            "internal_lanes": [":j_b_0"],
                        }
                    ],
                },
            ]
        },
        conflict_matrix={
            "matrix": {
                "A": {
                    "B": {
                        "conflict": True,
                        "geometry_evidence": {
                            "crossing_points": [
                                {
                                    "distance_from_stop_line_a_m": 5,
                                    "distance_from_stop_line_b_m": 5,
                                    "incoming_lanes_a": ["in_a_0"],
                                    "incoming_lanes_b": ["in_b_0"],
                                    "lane_a": ":j_a_0",
                                    "lane_b": ":j_b_0",
                                }
                            ],
                            "merge_points": [],
                        },
                    }
                }
            }
        },
        net_path=net_path,
    )
    rows = {
        "a": [
            {
                "simulation_time": 1,
                "movement_id": "A",
                "edge_id": "in_a",
                "lane_id": "in_a_0",
                "lane_position": 0,
                "distance_to_stop_line": 5,
            },
            {
                "simulation_time": 2,
                "movement_id": "A",
                "edge_id": ":j_a",
                "lane_id": ":j_a_0",
                "lane_position": 1,
                "distance_to_stop_line": None,
            },
                {
                    "simulation_time": 3,
                    "movement_id": "A",
                    "edge_id": ":j_a",
                    "lane_id": ":j_a_0",
                    "lane_position": 11,
                    "distance_to_stop_line": None,
                },
                {
                    "simulation_time": 4,
                    "movement_id": "A",
                    "edge_id": "out_a",
                    "lane_id": "out_a_0",
                    "lane_position": 5,
                    "distance_to_stop_line": None,
                },
        ],
        "b": [
            {
                "simulation_time": 5,
                "movement_id": "B",
                "edge_id": "in_b",
                "lane_id": "in_b_0",
                "lane_position": 0,
                "distance_to_stop_line": 5,
            },
            {
                "simulation_time": 6,
                "movement_id": "B",
                "edge_id": ":j_b",
                "lane_id": ":j_b_0",
                "lane_position": 1,
                "distance_to_stop_line": None,
            },
                {
                    "simulation_time": 7,
                    "movement_id": "B",
                    "edge_id": ":j_b",
                    "lane_id": ":j_b_0",
                    "lane_position": 11,
                    "distance_to_stop_line": None,
                },
                {
                    "simulation_time": 8,
                    "movement_id": "B",
                    "edge_id": "out_b",
                    "lane_id": "out_b_0",
                    "lane_position": 5,
                    "distance_to_stop_line": None,
                },
        ],
    }
    pet, evidence = calculator.pair_pet("a", "b", trajectories=rows)
    minimum = calculator.minimum_pet(trajectories=rows)

    assert pet is not None and pet > 1.0
    assert evidence["geometry_pet_available"] is True
    assert minimum.minimum_pair_ids == ("a", "b")
    assert minimum.minimum_pet_seconds == pet


def test_matrix_aggregation_does_not_call_a_tie_significant() -> None:
    comparison = {
        "pair_contract": {"target_icv_penetration": 0.2},
        "paired_delta": {
            "icv": {
                "mean_waiting_time_delta_seconds": 0.0,
                "mean_time_loss_delta_seconds": -0.2,
            }
        },
        "efficiency_delta": {"measurement_arrival_throughput_vph": 0.0},
        "native": {
            "collision_count": 0,
            "surrogate_safety": {"critical_encounter_count": 0},
        },
        "controlled": {
            "collision_count": 0,
            "surrogate_safety": {"critical_encounter_count": 0},
        },
        "eligible_for_aggregate": True,
        "no_regression_passed": True,
    }

    report = aggregate_paired_matrix([comparison], bootstrap_samples=20)

    assert report["all_penetrations_safety_noninferior"] is True
    assert report["all_penetrations_efficiency_significant"] is False
    assert report["formal_acceptance_passed"] is False


def test_paired_safety_keeps_unattributed_icv_events_and_rejects_pet_overlap() -> None:
    unavailable = {
        "surrogate_safety": {
            "control_relevance_available": False,
            "critical_encounter_count": 4,
            "icv_involved_critical_encounter_count": 2,
            "icv_involved_control_relevant_critical_encounter_count": 0,
        }
    }
    overlap = {
        "surrogate_safety": {
            "control_relevance_available": True,
            "icv_involved_critical_encounter_count": 1,
            "icv_involved_control_relevant_critical_encounter_count": 1,
            "critical_measure_control_relevance": [
                {
                    "classification": "control_relevant",
                    "measure": "PET",
                    "value": 0.0,
                }
            ],
        }
    }

    assert _paired_safety_critical_count(unavailable) == 2
    assert _paired_safety_critical_count(overlap) == 1
    assert _control_relevant_overlap_count(overlap) == 1
