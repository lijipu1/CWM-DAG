from __future__ import annotations

import pytest

from src.control.safety_gate import SafetyContext, SafetyGate, SafetyGateConfig
from src.env.safety_checker import (
    ConflictOccupancy,
    HierarchicalSafetyChecker,
    KinematicState,
    constant_velocity_ttc,
    post_encroachment_time,
)
from src.phase.candidate_generator import CandidatePhase
from src.phase.grant_manager import Grant
from src.phase.icv_request import ICVRequest
from src.models.vlm_planner import VLMGuidance


def _candidate(phase_id: str, feasible: bool = True) -> CandidatePhase:
    return CandidatePhase(
        phase_id=phase_id,
        movement_ids=() if phase_id == "phase_clearance" else ("N_S",),
        requested_vehicle_ids=(),
        rejected_vehicle_ids=(),
        rejection_reasons={},
        related_hdv_ids=(),
        occupied_conflict_zones=(),
        downstream_status={},
        feasible=feasible,
    )


def test_constant_velocity_ttc_and_pet() -> None:
    ego = KinematicState(0.0, 0.0, 5.0, 0.0, 1.0)
    other = KinematicState(12.0, 0.0, 0.0, 0.0, 1.0)
    assert constant_velocity_ttc(ego, other) == pytest.approx(2.0)
    assert post_encroachment_time(ConflictOccupancy(1.0, 2.0), ConflictOccupancy(3.5, 4.0)) == 1.5
    assert post_encroachment_time(ConflictOccupancy(1.0, 3.0), ConflictOccupancy(2.0, 4.0)) == 0.0


def test_phase_filter_never_reenables_m7_infeasible_candidate() -> None:
    checker = HierarchicalSafetyChecker(SafetyGate(), maximum_phase_collision_probability=0.05)
    results = checker.filter_phases(
        [_candidate("phase_clearance"), _candidate("phase_a", False), _candidate("phase_b")],
        {"phase_clearance": 0.0, "phase_a": 0.0, "phase_b": 0.1},
    )
    assert results[0].allowed
    assert not results[1].allowed
    assert "m7_rule_infeasible" in results[1].rejection_reasons
    assert not results[2].allowed


def test_missing_diffusion_risk_fails_closed() -> None:
    checker = HierarchicalSafetyChecker(SafetyGate(), require_diffusion_risk=True)
    result = checker.filter_phases([_candidate("phase_a")], {})[0]
    assert not result.allowed
    assert result.rejection_reasons == ("diffusion_risk_unavailable",)


def test_safety_denied_enter_falls_back_to_native_sumo() -> None:
    checker = HierarchicalSafetyChecker(SafetyGate())
    request = ICVRequest("icv_1", "N_S", "N", "S", "N_0", 5.0, 2.0, 0.0, 0.0, 2.5, True, False)
    grant = Grant("grant_1", "icv_1", "N_S", "phase_n", 0.0, 0.0, 5.0)
    outcome = checker.evaluate_vehicle_action(
        request=request,
        grant=grant,
        simulation_time=1.0,
        context=SafetyContext(ttc=0.5),
        tactical_action="ENTER",
        motion_action="ACCELERATE",
    )
    assert outcome.fallback_required
    assert outcome.executed_control_mode == "SUMO_WAIT"
    assert outcome.executed_motion_action is None
    assert "ttc" in outcome.reason_codes


def test_sumo_native_priority_is_observed_without_creating_a_control_cycle() -> None:
    checker = HierarchicalSafetyChecker(SafetyGate())
    request = ICVRequest("icv_1", "N_S", "N", "S", "N_0", 5.0, 2.0, 0.0, 0.0, 2.5, True, False)
    grant = Grant("grant_1", "icv_1", "N_S", "phase_n", 0.0, 0.0, 5.0)

    outcome = checker.evaluate_vehicle_action(
        request=request,
        grant=grant,
        simulation_time=1.0,
        context=SafetyContext(native_priority_open=False),
        tactical_action="ENTER",
        motion_action="KEEP",
    )

    assert not outcome.fallback_required


def test_physical_hdv_conflict_cannot_be_overridden_by_noisy_pet() -> None:
    checker = HierarchicalSafetyChecker(SafetyGate())
    request = ICVRequest(
        "icv_1", "N_S", "N", "S", "N_0", 1.0, 0.0, 0.0, 0.0, 1.0, True, False
    )
    grant = Grant("grant_1", "icv_1", "N_S", "phase_n", 0.0, 0.0, 5.0)

    outcome = checker.evaluate_vehicle_action(
        request=request,
        grant=grant,
        simulation_time=1.0,
        context=SafetyContext(
            physical_hdv_conflict_vehicle_ids=("hdv_close",),
            pet=1.8,
        ),
        tactical_action="ENTER",
        motion_action="ACCELERATE",
    )

    assert outcome.fallback_required
    assert "physical_hdv_conflict" in outcome.reason_codes


def test_exact_native_safe_gap_clears_coarse_physical_hdv_conflict() -> None:
    checker = HierarchicalSafetyChecker(
        SafetyGate(
            SafetyGateConfig(occupancy_requires_predicted_overlap=True)
        )
    )
    request = ICVRequest(
        "icv_1", "N_S", "N", "S", "N_0", 1.0, 0.0, 0.0, 0.0, 1.0, True, False
    )
    grant = Grant("grant_1", "icv_1", "N_S", "phase_n", 0.0, 0.0, 5.0)

    outcome = checker.evaluate_vehicle_action(
        request=request,
        grant=grant,
        simulation_time=1.0,
        context=SafetyContext(
            physical_hdv_conflict_vehicle_ids=("hdv_close",),
            exact_junction_foes_available=True,
            native_priority_open=True,
            conflict_zone_occupied=True,
            hdv_conflict_vehicle_ids=("hdv_close",),
            ttc=3.0,
            pet=1.8,
        ),
        tactical_action="ENTER",
        motion_action="ACCELERATE",
    )

    assert not outcome.fallback_required
    assert "physical_hdv_conflict" not in outcome.reason_codes


def test_unsigned_pet_cannot_reverse_hdv_precedence() -> None:
    checker = HierarchicalSafetyChecker(
        SafetyGate(
            SafetyGateConfig(occupancy_requires_predicted_overlap=True)
        )
    )
    request = ICVRequest(
        "icv_1", "N_S", "N", "S", "N_0", 0.1, 0.0, 0.0, 0.0, 1.0, True, False
    )
    grant = Grant("grant_1", "icv_1", "N_S", "phase_n", 0.0, 0.0, 5.0)

    outcome = checker.evaluate_vehicle_action(
        request=request,
        grant=grant,
        simulation_time=1.0,
        context=SafetyContext(
            conflicting_vehicle_ids=("hdv_first",),
            physical_hdv_conflict_vehicle_ids=("hdv_first",),
            hdv_precedence_vehicle_ids=("hdv_first",),
            exact_junction_foes_available=True,
            native_priority_open=True,
            ttc=3.0,
            pet=2.9,
        ),
        tactical_action="ENTER",
        motion_action="ACCELERATE",
    )

    assert outcome.fallback_required
    assert "hdv_precedence" in outcome.reason_codes


def test_unavoidable_icv_conflict_cannot_be_overridden_by_predicted_pet() -> None:
    checker = HierarchicalSafetyChecker(SafetyGate())
    request = ICVRequest(
        "icv_1", "N_S", "N", "S", "N_0", 1.0, 0.0, 0.0, 0.0, 1.0, True, False
    )
    grant = Grant("grant_1", "icv_1", "N_S", "phase_n", 0.0, 0.0, 5.0)

    outcome = checker.evaluate_vehicle_action(
        request=request,
        grant=grant,
        simulation_time=1.0,
        context=SafetyContext(
            physical_icv_conflict_vehicle_ids=("icv_committed",),
            exact_junction_foes_available=True,
            native_priority_open=True,
            pet=2.6,
        ),
        tactical_action="ENTER",
        motion_action="ACCELERATE",
    )

    assert outcome.fallback_required
    assert "physical_icv_conflict" in outcome.reason_codes


def test_vlm_guidance_can_only_tighten_reviewed_safety_thresholds() -> None:
    checker = HierarchicalSafetyChecker(
        SafetyGate(), maximum_phase_collision_probability=0.05
    )
    checker.apply_vlm_guidance(
        VLMGuidance(
            minimum_ttc_delta=0.5,
            minimum_pet_delta=0.2,
            collision_threshold_multiplier=0.8,
        )
    )
    assert checker.gate.config.minimum_ttc == 3.0
    assert checker.gate.config.minimum_pet == 1.7
    assert checker.maximum_phase_collision_probability == pytest.approx(0.04)
    with pytest.raises(ValueError, match="outside reviewed bounds"):
        checker.apply_vlm_guidance(VLMGuidance(minimum_ttc_delta=-0.1))
