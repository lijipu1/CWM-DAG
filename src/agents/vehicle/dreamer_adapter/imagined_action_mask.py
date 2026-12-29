from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .imagined_safety_features import ImaginedSafetyThresholds


@dataclass(frozen=True)
class ImaginedActionMaskSummary:
    actor_allowed_count: int
    unauthorized_count: int
    inside_conflict_zone_count: int
    safety_denied_count: int
    tactical_wait_legal_count: int
    tactical_enter_legal_count: int
    motion_eligible_count: int
    conservative_mask_count: int


def mask_design_audit(thresholds: ImaginedSafetyThresholds) -> dict[str, Any]:
    return {
        "representation": "shared_rssm_two_actor_heads",
        "requested_tactical_action": ["WAIT", "ENTER"],
        "requested_motion_action": ["ACCELERATE", "KEEP", "DECELERATE", "STOP"],
        "action_vector_components": [
            "requested_tactical_onehot_2",
            "requested_motion_onehot_4_or_zero_when_masked",
            "motion_legal_mask_4",
            "executed_control_mode_onehot_2",
            "safety_allowed_flag",
        ],
        "hard_rules": {
            "unauthorized_icv": "no_actor_call_and_sumo_wait",
            "hdv": "no_vehicle_actor_call",
            "wait": "motion_actor_not_sampled_motion_mask_zero",
            "safety_denied_enter": "requested_ENTER_is_logged_but_executed_control_is_SUMO_WAIT_and_motion_mask_zero",
            "inside_conflict_zone": "ordinary_WAIT_masked_out_continue_ENTER_semantics_only",
        },
        "conservative_masking": {
            "minimum_ttc": thresholds.minimum_ttc,
            "minimum_pet": thresholds.minimum_pet,
            "downstream_min_space": thresholds.downstream_min_space,
            "unknown_safety": "mask_motion_and_keep_SUMO_WAIT",
            "at_least_one_legal_tactical_action": True,
        },
        "safety_gate_online_execution": "SafetyGate remains external and authoritative; imagined masks do not bypass it.",
    }

