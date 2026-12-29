from __future__ import annotations

from src.control.joint_coordination import (
    JointCoordinationAction,
    VehiclePassageIntent,
)
from src.baselines.joint_counterfactual_branch_runner import (
    JOINT_ACTOR_ONPOLICY_BRANCH_STRATEGIES,
    JOINT_ACTOR_GRAPH_BRANCH_STRATEGIES,
    JOINT_ACTOR_TIMING_BRANCH_STRATEGIES,
    JOINT_BOUNDARY_BRANCH_STRATEGIES,
    JOINT_LOCAL_BRANCH_STRATEGIES,
    CounterfactualJointIntentProvider,
    JOINT_BRANCH_STRATEGIES,
    _plan_signature,
    _lane_pair_has_geometry_conflict,
    _planned_pair_pet_observation_time,
    _responsive_boundary_pairs,
    counterfactual_joint_action,
    _trajectory_sample_due,
)
from src.phase.icv_request import ICVRequest
from src.control.joint_coordination import JointCoordinationContext
from src.control.joint_coordination import (
    CoordinatedVehiclePassage,
    JointCoordinationConfig,
    JointCoordinationPlan,
    PairwiseConflictSchedule,
)


def _teacher() -> JointCoordinationAction:
    return JointCoordinationAction(
        simulation_time=10.0,
        intents=(
            VehiclePassageIntent("a", 0.9, 12.0, 9.0, 0.5),
            VehiclePassageIntent("b", 0.2, 13.0, 8.0, 0.5),
        ),
        source="teacher",
    )


def test_joint_counterfactual_strategies_change_continuous_intents() -> None:
    teacher = _teacher()
    actions = {
        strategy: counterfactual_joint_action(teacher, strategy=strategy)
        for strategy in JOINT_BRANCH_STRATEGIES
    }

    assert actions["teacher"].intents == teacher.intents
    assert actions["reverse_priority"].intents[0].priority < (
        actions["reverse_priority"].intents[1].priority
    )
    assert actions["compressed_arrival"].intents[0].desired_arrival_time < 12.0
    assert actions["compressed_arrival"].intents[0].target_crossing_speed >= 10.0
    assert actions["conservative_delay"].intents[1].desired_arrival_time > 13.0
    assert actions["conservative_delay"].intents[0].target_crossing_speed <= 8.0


def test_actor_base_counterfactual_uses_fixed_model_action() -> None:
    base = JointCoordinationAction(
        simulation_time=10.0,
        intents=(
            VehiclePassageIntent("a", 0.1, 11.5, 7.5, 0.4),
            VehiclePassageIntent("b", 0.8, 12.0, 8.5, 0.6),
        ),
        source="dreamer_actor",
    )
    provider = CounterfactualJointIntentProvider(
        "actor_base",
        forced_time=10.0,
        forced_until=20.0,
        base_action=base,
    )
    context = JointCoordinationContext(
        simulation_time=10.0,
        requests=(
            _request("a", "E_S", "east", 11.5),
            _request("b", "N_S", "north", 12.0),
        ),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )

    action = provider.select(context)

    assert JOINT_ACTOR_ONPOLICY_BRANCH_STRATEGIES[0] == "actor_base"
    assert action.intents == base.intents
    assert action.source == "sumo_counterfactual_joint_actor_base"


def test_actor_timing_counterfactual_advances_single_icv_to_kinematic_eta() -> None:
    base = JointCoordinationAction(
        simulation_time=10.0,
        intents=(VehiclePassageIntent("a", 0.2, 16.0, 7.0, 0.2),),
        source="dreamer_actor",
    )
    context = JointCoordinationContext(
        simulation_time=10.0,
        requests=(_request("a", "E_S", "east", 12.0),),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )

    eta = counterfactual_joint_action(
        base, strategy="actor_kinematic_eta", context=context
    )
    fast = counterfactual_joint_action(
        base, strategy="actor_kinematic_eta_fast", context=context
    )

    assert JOINT_ACTOR_TIMING_BRANCH_STRATEGIES[0] == "actor_base"
    assert eta.intents[0].desired_arrival_time == 12.0
    assert eta.intents[0].target_crossing_speed == 7.0
    assert fast.intents[0].desired_arrival_time == 12.0
    assert fast.intents[0].priority == 0.9
    assert fast.intents[0].target_crossing_speed == 11.0


def test_actor_timing_branch_resumes_actor_after_commitment() -> None:
    class BaseProvider:
        def select(self, context: JointCoordinationContext) -> JointCoordinationAction:
            return JointCoordinationAction(
                simulation_time=context.simulation_time,
                intents=(
                    VehiclePassageIntent(
                        "a", 0.2, context.simulation_time + 6.0, 7.0, 0.2
                    ),
                ),
                source="forked_actor",
            )

        def record_executed(
            self,
            _context: JointCoordinationContext,
            _action: JointCoordinationAction,
        ) -> None:
            return None

        def reset(self) -> None:
            return None

    request = _request("a", "E_S", "east", 12.0)
    context = JointCoordinationContext(
        simulation_time=10.0,
        requests=(request,),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )
    provider = CounterfactualJointIntentProvider(
        "actor_kinematic_eta",
        forced_time=10.0,
        forced_until=20.0,
        graph_commitment_seconds=2.0,
        base_action=BaseProvider().select(context),
        base_provider=BaseProvider(),
    )

    first = provider.select(context)
    provider.record_executed(context, first)
    resumed = provider.select(
        JointCoordinationContext(
            simulation_time=12.2,
            requests=(
                _request("a", "E_S", "east", 14.2),
            ),
            vehicle_states=(),
            fixed_occupancies=(),
            previous_plan=None,
        )
    )

    assert first.intents[0].desired_arrival_time == 12.0
    assert resumed.source == "forked_actor"
    assert resumed.intents[0].desired_arrival_time == 18.2


def test_fixed_actor_base_rejects_changed_request_identity() -> None:
    provider = CounterfactualJointIntentProvider(
        "actor_base",
        forced_time=10.0,
        forced_until=20.0,
        base_action=JointCoordinationAction(
            simulation_time=10.0,
            intents=(VehiclePassageIntent("a", 0.5, 12.0, 8.0, 0.5),),
            source="dreamer_actor",
        ),
    )
    context = JointCoordinationContext(
        simulation_time=10.0,
        requests=(_request("b", "N_S", "north", 12.0),),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )

    import pytest

    with pytest.raises(ValueError, match="differs from active requests"):
        provider.select(context)


def test_joint_projected_plan_signature_ignores_policy_name() -> None:
    base = {
        "passages": [
            {
                "vehicle_id": "a",
                "movement_id": "E_S",
                "target_stopline_time": 12.0,
                "target_crossing_speed": 9.0,
                "requires_stop": False,
            }
        ],
        "rejected_vehicle_ids": [],
        "all_hard_constraints_satisfied": True,
        "source": "one",
    }
    other = {**base, "source": "two"}

    assert _plan_signature(base, forced_time=10.0) == _plan_signature(
        other, forced_time=10.0
    )


def test_joint_counterfactual_provider_persists_over_rollout_window() -> None:
    provider = CounterfactualJointIntentProvider(
        "conservative_delay", forced_time=10.0, forced_until=15.0
    )
    context = JointCoordinationContext(
        simulation_time=12.0,
        requests=(),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )
    provider.teacher.select = lambda _context: JointCoordinationAction(
        simulation_time=12.0,
        intents=_teacher().intents,
        source="teacher",
    )

    action = provider.select(context)

    assert action.source == "sumo_counterfactual_joint_conservative_delay"
    assert provider.forced_selection_count == 1


def test_boundary_provider_persists_hard_projected_target_without_accumulation() -> (
    None
):
    provider = CounterfactualJointIntentProvider(
        "boundary_extra_buffer",
        forced_time=10.0,
        forced_until=20.0,
        conflict_matrix={
            "E_S": {
                "N_S": {
                    "conflict": True,
                    "geometry_evidence": {
                        "crossing_points": [
                            {
                                "incoming_lanes_a": ["east"],
                                "incoming_lanes_b": ["north"],
                            }
                        ]
                    },
                }
            }
        },
    )
    context = JointCoordinationContext(
        simulation_time=10.0,
        requests=(
            _request("a", "E_S", "east", 12.0),
            _request("b", "N_S", "north", 13.0),
        ),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )
    provider.teacher.select = lambda _context: JointCoordinationAction(
        simulation_time=_context.simulation_time,
        intents=_teacher().intents,
        source="teacher",
    )
    first = provider.select(context)
    executed = JointCoordinationAction(
        simulation_time=10.0,
        intents=(
            VehiclePassageIntent("a", 1.0, 12.2, 9.0, 1.0),
            VehiclePassageIntent("b", 0.99, 14.7, 9.0, 1.0),
        ),
        source="hard_projected",
    )
    provider.record_executed(context, executed)
    second = provider.select(
        JointCoordinationContext(
            simulation_time=10.2,
            requests=context.requests,
            vehicle_states=(),
            fixed_occupancies=(),
            previous_plan=None,
        )
    )

    assert first.intents[1].desired_arrival_time == 14.5
    assert {row.vehicle_id: row.desired_arrival_time for row in second.intents} == {
        "a": 12.2,
        "b": 14.7,
    }
    assert second.source.endswith("_persistent")


def test_boundary_branch_continues_forked_actor_after_first_action() -> None:
    class BaseProvider:
        def __init__(self) -> None:
            self.select_times: list[float] = []
            self.committed_times: list[float] = []

        def select(self, context: JointCoordinationContext) -> JointCoordinationAction:
            self.select_times.append(context.simulation_time)
            return JointCoordinationAction(
                simulation_time=context.simulation_time,
                intents=(
                    VehiclePassageIntent("a", 0.4, 12.4, 8.0, 0.5),
                    VehiclePassageIntent("b", 0.3, 13.4, 8.0, 0.5),
                    VehiclePassageIntent(
                        "c", 0.8, context.simulation_time + 1.0, 10.0, 0.6
                    ),
                ),
                source="forked_actor",
            )

        def record_executed(
            self,
            context: JointCoordinationContext,
            _action: JointCoordinationAction,
        ) -> None:
            self.committed_times.append(context.simulation_time)

        def reset(self) -> None:
            self.select_times.clear()
            self.committed_times.clear()

    base_provider = BaseProvider()
    first_action = JointCoordinationAction(
        simulation_time=10.0,
        intents=(
            VehiclePassageIntent("a", 1.0, 12.0, 9.0, 1.0),
            VehiclePassageIntent("b", 0.99, 14.5, 9.0, 1.0),
            VehiclePassageIntent("c", 0.5, 11.0, 8.0, 0.5),
        ),
        source="actor_at_branch",
    )
    provider = CounterfactualJointIntentProvider(
        "actor_base",
        forced_time=10.0,
        forced_until=20.0,
        target_pair_ids=("a", "b"),
        base_action=first_action,
        base_provider=base_provider,
    )
    requests = (
        _request("a", "E_S", "east", 12.0),
        _request("b", "N_S", "north", 13.0),
        _request("c", "S_R", "south", 11.0),
    )
    first_context = JointCoordinationContext(
        simulation_time=10.0,
        requests=requests,
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )

    selected = provider.select(first_context)
    provider.record_executed(first_context, selected)
    second = provider.select(
        JointCoordinationContext(
            simulation_time=10.2,
            requests=requests,
            vehicle_states=(),
            fixed_occupancies=(),
            previous_plan=None,
        )
    )

    assert base_provider.select_times == [10.0, 10.2]
    assert base_provider.committed_times == [10.0]
    by_id = {intent.vehicle_id: intent for intent in second.intents}
    assert by_id["a"].desired_arrival_time == 12.0
    assert by_id["b"].desired_arrival_time == 14.5
    assert by_id["c"].desired_arrival_time == 11.2


def test_graph_branch_holds_two_seconds_then_resumes_forked_actor() -> None:
    class BaseProvider:
        def __init__(self) -> None:
            self.committed_times: list[float] = []

        def select(self, context: JointCoordinationContext) -> JointCoordinationAction:
            return JointCoordinationAction(
                simulation_time=context.simulation_time,
                intents=(
                    VehiclePassageIntent(
                        "a", 0.2, context.simulation_time + 3.0, 8.0, 0.5
                    ),
                    VehiclePassageIntent(
                        "b", 0.8, context.simulation_time + 3.0, 8.0, 0.5
                    ),
                ),
                source="forked_actor",
            )

        def record_executed(
            self,
            context: JointCoordinationContext,
            _action: JointCoordinationAction,
        ) -> None:
            self.committed_times.append(context.simulation_time)

        def reset(self) -> None:
            self.committed_times.clear()

    requests = (
        _request("a", "E_S", "east", 11.0),
        _request("b", "N_S", "north", 11.0),
    )
    first_context = JointCoordinationContext(
        simulation_time=10.0,
        requests=requests,
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )
    base_provider = BaseProvider()
    provider = CounterfactualJointIntentProvider(
        "graph_parallel_actor",
        forced_time=10.0,
        forced_until=30.0,
        graph_commitment_seconds=2.0,
        conflict_matrix={
            "E_S": {
                "N_S": {
                    "conflict": True,
                    "geometry_evidence": {
                        "crossing_points": [
                            {
                                "incoming_lanes_a": ["east"],
                                "incoming_lanes_b": ["north"],
                            }
                        ]
                    },
                }
            }
        },
        base_action=base_provider.select(first_context),
        base_provider=base_provider,
    )

    first = provider.select(first_context)
    provider.record_executed(first_context, first)
    held = provider.select(
        JointCoordinationContext(
            simulation_time=10.2,
            requests=requests,
            vehicle_states=(),
            fixed_occupancies=(),
            previous_plan=None,
        )
    )
    resumed = provider.select(
        JointCoordinationContext(
            simulation_time=12.2,
            requests=requests,
            vehicle_states=(),
            fixed_occupancies=(),
            previous_plan=None,
        )
    )

    assert JOINT_ACTOR_GRAPH_BRANCH_STRATEGIES[0] == "actor_base"
    assert first.source == "sumo_counterfactual_joint_graph_parallel_actor"
    assert provider.commitment_vehicle_ids == ("b", "a")
    assert held.source.endswith("_persistent")
    assert resumed.source == "forked_actor"
    assert base_provider.committed_times == [10.0]


def test_local_joint_counterfactuals_change_at_most_two_intents() -> None:
    teacher = _teacher()

    for strategy in JOINT_LOCAL_BRANCH_STRATEGIES:
        action = counterfactual_joint_action(teacher, strategy=strategy)
        changed = sum(
            left != right
            for left, right in zip(teacher.intents, action.intents, strict=True)
        )
        assert 1 <= changed <= 2


def test_boundary_joint_counterfactual_adds_buffer_to_later_conflict() -> None:
    teacher = _teacher()
    context = JointCoordinationContext(
        simulation_time=10.0,
        requests=(
            _request("a", "E_S", "east", 12.0),
            _request("b", "N_S", "north", 13.0),
        ),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )
    matrix = {
        "E_S": {
            "N_S": {
                "conflict": True,
                "conflict_types": ["crossing"],
                "geometry_evidence": {
                    "crossing_points": [
                        {
                            "incoming_lanes_a": ["east"],
                            "incoming_lanes_b": ["north"],
                        }
                    ]
                },
            }
        },
        "N_S": {
            "E_S": {
                "conflict": True,
                "conflict_types": ["crossing"],
                "geometry_evidence": {
                    "crossing_points": [
                        {
                            "incoming_lanes_a": ["north"],
                            "incoming_lanes_b": ["east"],
                        }
                    ]
                },
            }
        },
    }

    minimum = counterfactual_joint_action(
        teacher,
        strategy="boundary_minimum_pet",
        context=context,
        conflict_matrix=matrix,
    )
    buffered = counterfactual_joint_action(
        teacher,
        strategy="boundary_extra_buffer",
        context=context,
        conflict_matrix=matrix,
    )

    minimum_by_id = {row.vehicle_id: row for row in minimum.intents}
    buffered_by_id = {row.vehicle_id: row for row in buffered.intents}
    assert JOINT_BOUNDARY_BRANCH_STRATEGIES == (
        "boundary_minimum_pet",
        "boundary_intermediate_buffer",
        "boundary_extra_buffer",
        "boundary_reverse_minimum_pet",
        "boundary_reverse_extra_buffer",
    )
    assert buffered_by_id["a"].desired_arrival_time == (
        minimum_by_id["a"].desired_arrival_time
    )
    assert minimum_by_id["b"].desired_arrival_time == 13.0
    assert buffered_by_id["b"].desired_arrival_time == 14.5


def test_boundary_reverse_counterfactual_inverts_pair_order() -> None:
    teacher = _teacher()
    context = JointCoordinationContext(
        simulation_time=10.0,
        requests=(
            _request("a", "E_S", "east", 12.0),
            _request("b", "N_S", "north", 13.0),
        ),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )

    action = counterfactual_joint_action(
        teacher,
        strategy="boundary_reverse_extra_buffer",
        context=context,
        conflict_matrix=_crossing_matrix(),
        target_pair_ids=("a", "b"),
    )
    by_id = {row.vehicle_id: row for row in action.intents}

    assert by_id["b"].priority > by_id["a"].priority
    assert by_id["b"].desired_arrival_time == 13.0
    assert by_id["a"].desired_arrival_time == 14.5


def test_boundary_joint_counterfactual_preserves_previous_executable_order() -> None:
    teacher = _teacher()
    previous = JointCoordinationPlan(
        simulation_time=9.8,
        passages=(
            _passage("a", "E_S", "east", 22.0),
            _passage("b", "N_S", "north", 12.0),
        ),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=2,
        source="previous",
    )
    context = JointCoordinationContext(
        simulation_time=10.0,
        requests=(
            _request("a", "E_S", "east", 12.0),
            _request("b", "N_S", "north", 13.0),
        ),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=previous,
    )
    matrix = _crossing_matrix()

    action = counterfactual_joint_action(
        teacher,
        strategy="boundary_extra_buffer",
        context=context,
        conflict_matrix=matrix,
        target_pair_ids=("a", "b"),
    )
    by_id = {row.vehicle_id: row for row in action.intents}

    assert by_id["b"].desired_arrival_time == 12.0
    assert by_id["a"].desired_arrival_time == 23.5


def test_lane_pair_geometry_rejects_unmapped_lane_combination() -> None:
    matrix = {
        "A": {
            "B": {
                "conflict": True,
                "geometry_evidence": {
                    "crossing_points": [
                        {
                            "incoming_lanes_a": ["a_0"],
                            "incoming_lanes_b": ["b_0"],
                        }
                    ]
                },
            }
        }
    }

    assert _lane_pair_has_geometry_conflict(matrix, "A", "a_0", "B", "b_0")
    assert not _lane_pair_has_geometry_conflict(matrix, "A", "a_1", "B", "b_0")


def test_strided_trajectory_sampling_keeps_fixed_frame_count() -> None:
    sampled = [
        step
        for step in range(100)
        if _trajectory_sample_due(step=step, horizon=25, stride=2)
    ]

    assert sampled == list(range(1, 50, 2))


def test_planned_pet_observation_requires_both_vehicle_tails_to_clear() -> None:
    plan = JointCoordinationPlan(
        simulation_time=10.0,
        passages=(),
        rejected_vehicle_ids=(),
        conflict_schedule=(
            PairwiseConflictSchedule(
                first_vehicle_id="a",
                second_vehicle_id="b",
                first_interval=(14.0, 15.2),
                second_interval=(17.0, 18.4),
                pet_seconds=1.8,
            ),
        ),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )

    assert _planned_pair_pet_observation_time(plan, target_pair_ids=("a", "b")) == 18.4


def test_responsive_boundary_pairs_respect_exclusion_and_limit() -> None:
    class Requests:
        @staticmethod
        def active_requests():
            return (
                _request("a", "E_S", "east", 12.0),
                _request("b", "N_S", "north", 13.0),
                _request("c", "S_S", "south", 14.0),
            )

    class Controller:
        request_manager = Requests()
        state_by_vehicle = {key: object() for key in ("a", "b", "c")}

        @staticmethod
        def _longitudinal_leader_info(_state):
            return None, None

    crossing = {
        "conflict": True,
        "geometry_evidence": {
            "crossing_points": [
                {
                    "incoming_lanes_a": ["east"],
                    "incoming_lanes_b": ["north", "south"],
                }
            ]
        },
    }
    matrix = {"E_S": {"N_S": crossing, "S_S": crossing}}

    pairs = _responsive_boundary_pairs(
        Controller(),
        conflict_matrix=matrix,
        excluded_pairs={frozenset(("a", "b"))},
        maximum_pairs=1,
    )

    assert pairs == (("a", "c"),)


def test_responsive_boundary_pairs_require_rolling_timing_flexibility() -> None:
    stopped = _request("a", "E_S", "east", 10.0, distance=0.5, speed=0.0)
    rolling = _request("b", "N_S", "north", 12.0)

    class Requests:
        @staticmethod
        def active_requests():
            return stopped, rolling

    class Controller:
        request_manager = Requests()
        state_by_vehicle = {key: object() for key in ("a", "b")}
        joint_config = JointCoordinationConfig()

        @staticmethod
        def _longitudinal_leader_info(_state):
            return None, None

    pairs = _responsive_boundary_pairs(
        Controller(),
        conflict_matrix=_crossing_matrix(),
        simulation_time=10.0,
        horizon_seconds=10.0,
    )

    assert pairs == ()


def _request(
    vehicle_id: str,
    movement_id: str,
    lane_id: str,
    eta: float,
    *,
    distance: float = 20.0,
    speed: float = 8.0,
) -> ICVRequest:
    return ICVRequest(
        vehicle_id=vehicle_id,
        movement_id=movement_id,
        approach=movement_id[0],
        turn=movement_id[-1],
        lane_id=lane_id,
        distance_to_stop_line=distance,
        speed=speed,
        request_time=9.0,
        waiting_time=0.0,
        estimated_arrival_time=eta,
        downstream_available=True,
        inside_conflict_zone=False,
    )


def _passage(
    vehicle_id: str,
    movement_id: str,
    lane_id: str,
    target_time: float,
) -> CoordinatedVehiclePassage:
    return CoordinatedVehiclePassage(
        vehicle_id=vehicle_id,
        movement_id=movement_id,
        lane_id=lane_id,
        target_stopline_time=target_time,
        target_crossing_speed=9.0,
        earliest_arrival_time=target_time - 1.0,
        latest_no_stop_arrival_time=target_time + 1.0,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.0,
    )


def _crossing_matrix() -> dict:
    def relation(left_lane: str, right_lane: str) -> dict:
        return {
            "conflict": True,
            "geometry_evidence": {
                "crossing_points": [
                    {
                        "incoming_lanes_a": [left_lane],
                        "incoming_lanes_b": [right_lane],
                    }
                ]
            },
        }

    return {
        "E_S": {"N_S": relation("east", "north")},
        "N_S": {"E_S": relation("north", "east")},
    }
