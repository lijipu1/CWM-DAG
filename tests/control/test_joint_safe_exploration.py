from __future__ import annotations

from dataclasses import dataclass

from src.control.joint_coordination import (
    JointCoordinationAction,
    JointCoordinationContext,
    VehiclePassageIntent,
)
from src.control.joint_safe_exploration import (
    JointSafeExplorationConfig,
    SafeExplorationJointIntentProvider,
)
from src.phase.icv_request import ICVRequest


def _request(vehicle_id: str, *, eta: float = 4.0) -> ICVRequest:
    return ICVRequest(
        vehicle_id=vehicle_id,
        movement_id="E_S",
        approach="E",
        turn="S",
        lane_id="lane_0",
        distance_to_stop_line=30.0,
        speed=8.0,
        request_time=0.0,
        waiting_time=0.0,
        estimated_arrival_time=eta,
        downstream_available=True,
        inside_conflict_zone=False,
    )


def _context(*requests: ICVRequest) -> JointCoordinationContext:
    return JointCoordinationContext(
        simulation_time=1.0,
        requests=requests,
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )


def test_cold_start_exploration_is_teacher_free_and_bounded() -> None:
    provider = SafeExplorationJointIntentProvider(
        JointSafeExplorationConfig(
            seed=7,
            exploration_probability=1.0,
            maximum_arrival_delay_seconds=0.8,
        )
    )
    context = _context(_request("icv_1"), _request("icv_2", eta=5.0))
    action = provider.select(context)
    repeated = provider.select(context)

    assert action is repeated
    assert {intent.vehicle_id for intent in action.intents} == {"icv_1", "icv_2"}
    assert all(intent.target_crossing_speed >= 8.0 for intent in action.intents)
    assert all(
        intent.desired_arrival_time
        <= next(
            request.estimated_arrival_time
            for request in context.requests
            if request.vehicle_id == intent.vehicle_id
        )
        + 0.8
        + 1.0e-9
        for intent in action.intents
    )
    audit = provider.audit()
    assert audit["teacher_policy_required"] is False
    assert audit["teacher_action_count"] == 0
    assert audit["exploration_action_count"] == 1
    assert audit["same_time_cache_hit_count"] == 1


@dataclass
class _FakeModel:
    select_count: int = 0
    commit_count: int = 0
    arrival_delay_seconds: float = 0.0

    def select(self, context: JointCoordinationContext) -> JointCoordinationAction:
        self.select_count += 1
        return JointCoordinationAction(
            simulation_time=context.simulation_time,
            intents=tuple(
                VehiclePassageIntent(
                    request.vehicle_id,
                    0.5,
                    request.estimated_arrival_time + self.arrival_delay_seconds,
                    9.0,
                    0.5,
                )
                for request in context.requests
            ),
            source="fake_dreamer",
        )

    def record_executed(
        self,
        _context: JointCoordinationContext,
        _action: JointCoordinationAction,
    ) -> None:
        self.commit_count += 1

    def reset(self) -> None:
        return None

    def audit(self) -> dict[str, int]:
        return {"actor_call_count": self.select_count}


def test_model_action_and_executed_projection_are_causally_forwarded() -> None:
    model = _FakeModel()
    provider = SafeExplorationJointIntentProvider(
        JointSafeExplorationConfig(seed=13, exploration_probability=0.0),
        model_provider=model,
    )
    context = _context(_request("icv_1"))
    action = provider.select(context)
    provider.record_executed(context, action)

    assert action.source == "dreamerv3_rs_joint_model"
    assert model.select_count == 1
    assert model.commit_count == 1
    assert provider.audit()["model_provider"]["actor_call_count"] == 1


def test_model_exploration_can_advance_an_overconservative_arrival() -> None:
    model = _FakeModel(arrival_delay_seconds=5.0)
    provider = SafeExplorationJointIntentProvider(
        JointSafeExplorationConfig(
            seed=17,
            exploration_probability=1.0,
            maximum_arrival_delay_seconds=0.8,
        ),
        model_provider=model,
    )

    action = provider.select(_context(_request("icv_1")))
    intent = action.intents[0]

    assert 4.0 <= intent.desired_arrival_time < 9.0
    audit = provider.audit()
    assert audit["arrival_advance_intent_count"] == 1
    assert audit["arrival_delay_intent_count"] == 0
    assert audit["arrival_time_exploration"] == (
        "full_model_to_kinematic_eta_advance_plus_bounded_delay"
    )
