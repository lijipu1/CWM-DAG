from src.control.control_mode import TacticalAction
from src.control.rule_tactical_policy import RuleTacticalPolicy
from src.control.safety_gate import SafetyContext
from src.phase.grant_manager import Grant
from src.phase.icv_request import ICVRequest


def _request() -> ICVRequest:
    return ICVRequest(
        "icv_1", "E_S", "E", "S", "edge_0", 5.0, 2.0, 0.0, 0.0, 2.5, True, False
    )


def _grant() -> Grant:
    return Grant("grant_1", "icv_1", "E_S", "phase_e", 0.0, 0.0, 10.0)


def test_default_rule_tactical_policy_blocks_short_leader_gap() -> None:
    decision = RuleTacticalPolicy().decide(
        request=_request(),
        grant=_grant(),
        simulation_time=1.0,
        context=SafetyContext(leader_gap=3.0),
    )

    assert decision.tactical_action == TacticalAction.WAIT


def test_curriculum_policy_delegates_platoon_gap_and_uses_predictive_pet() -> None:
    decision = RuleTacticalPolicy(
        delegate_leader_gap_to_sumo=True,
        predictive_conflict_zone_release=True,
    ).decide(
        request=_request(),
        grant=_grant(),
        simulation_time=1.0,
        context=SafetyContext(
            leader_gap=3.0,
            conflict_zone_occupied=True,
            hdv_conflict_vehicle_ids=("hdv_1",),
            pet=2.0,
        ),
    )

    assert decision.tactical_action == TacticalAction.ENTER
