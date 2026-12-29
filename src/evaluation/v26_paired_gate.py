from __future__ import annotations

import math
from typing import Any, Mapping


def projection_intervention_rate(summary: Mapping[str, Any]) -> float:
    """Return the share of active v26 intents rejected by the projector."""

    planned = float(summary.get("joint_planned_vehicle_steps") or 0.0)
    held = float(summary.get("joint_projection_hold_vehicle_steps") or 0.0)
    if (
        not math.isfinite(planned)
        or not math.isfinite(held)
        or planned < 0.0
        or held < 0.0
    ):
        raise ValueError("v26 projection counters must be finite and non-negative.")
    active = planned + held
    return 0.0 if active <= 0.0 else held / active
