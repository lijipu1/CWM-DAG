"""Learned occupancy world model for uncontrolled vehicles (HDVs).

The conflict-gap planner needs, for every human-driven vehicle that has
precedence over an ICV, *when* that HDV will reach and clear a conflict
point.  The analytical model (maximum-acceleration earliest arrival,
nominal-acceleration clearance) ignores what actually governs an HDV near a
priority junction: queues, its own leader, the vehicles it must yield to and
how long it has already waited.  Logged closed-loop data show the analytical
interval is mislocated: the earliest arrival is a median 1 s (95th
percentile 13 s) too early, and the clearance is too early in 57 % of cases.

This module holds

* ``hdv_context_features``: the context vector, computed identically online
  and when logging training data (no train/serve skew).  The analytical
  interval itself is an input, so the network learns a residual correction
  of the physics prior rather than the whole motion.
* ``OccupancyQuantileModel``: a small MLP exported to numpy, giving monotone
  quantiles of the time until the HDV front reaches the conflict entry and
  until its rear clears it, plus split-conformal offsets estimated on
  held-out seeds.

The model only *informs* the occupancy interval.  How the planner combines
it with the analytical interval (never earlier than the physical
earliest arrival) is decided in the controller.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

FEATURE_NAMES = (
    "d_enter_m",
    "d_clear_m",
    "speed_mps",
    "acceleration_mps2",
    "hold_gap_m",
    "inside",
    "analytic_start_s",
    "analytic_end_s",
    "nominal_reach_s",
    "leader_gap_m",
    "leader_speed_mps",
    "leader_stopped",
    "leader_is_icv",
    "queue_ahead",
    "waiting_time_s",
    "priority_foes_30s",
    "priority_foe_first_s",
    "priority_foe_stream_s",
    "merge",
    "speed_factor",
    "approach_E",
    "approach_W",
    "approach_N",
    "approach_S",
    "turn_L",
    "turn_S",
    "turn_R",
)
TARGETS = ("enter_s", "clear_s")


def regime(features: np.ndarray) -> str:
    """Kinematic regime used for group-conditional (Mondrian) calibration."""

    speed = float(features[2])
    distance = float(features[0])
    s = "stopped" if speed < 0.5 else ("slow" if speed < 5.0 else "moving")
    d = "near" if distance < 15.0 else ("mid" if distance < 60.0 else "far")
    return f"{s}_{d}"
_HORIZON_CAP_S = 40.0


def _travel(distance: float, v0: float, a: float, vmax: float) -> float:
    if distance <= 0.0:
        return 0.0
    v0 = max(0.0, min(v0, vmax))
    t_acc = (vmax - v0) / a
    d_acc = v0 * t_acc + 0.5 * a * t_acc * t_acc
    if distance <= d_acc:
        return (-v0 + math.sqrt(v0 * v0 + 2.0 * a * distance)) / a
    return t_acc + (distance - d_acc) / vmax


def hdv_context_features(
    controller: Any,
    other: Any,
    s_point: float,
    buffer: float,
    merge: bool,
    now: float,
    vehicles: Mapping[str, Any],
    start: float,
    end: float,
) -> np.ndarray:
    cfg = controller.gap_config
    geometry = controller.geometry
    conn = other.connection
    length = cfg.vehicle_length_m
    d_enter = s_point - buffer - other.s
    d_clear = s_point + buffer + length - other.s
    leader_gap, leader_speed, leader_stopped, leader_icv = 100.0, cfg.maximum_speed_mps, 0.0, 0.0
    queue = 0
    for u in vehicles.values():
        if u.vehicle_id == other.vehicle_id or u.connection.from_lane != conn.from_lane:
            continue
        if u.s <= other.s:
            continue
        gap = u.s - other.s - length
        if gap < leader_gap:
            leader_gap = max(0.0, gap)
            leader_speed = u.speed
            leader_stopped = float(u.speed < 0.5)
            leader_icv = float(u.vehicle_type == "ICV")
        if u.s < conn.hold_point and u.speed < 2.0:
            queue += 1
    # Vehicles the HDV must yield to and that can still reach a shared point.
    plans = getattr(controller, "last_plans", {})
    first, count, stream_end = _HORIZON_CAP_S, 0, 0.0
    for u in vehicles.values():
        if u.vehicle_id == other.vehicle_id or not geometry.yields(conn, u.connection):
            continue
        points = geometry.conflicts.get((conn.from_lane, u.connection.from_lane))
        if not points:
            continue
        for s_h, s_o, _m, b_h, b_o in points:
            if u.s - length > s_o + b_o or s_h - b_h < other.s:
                continue
            plan = plans.get(u.vehicle_id)
            if plan is not None:
                arrive = plan.time_at(s_o - b_o, now, u) - now
                clear = plan.time_at(s_o + b_o + length, now, u) - now
            else:
                arrive = _travel(s_o - b_o - u.s, u.speed, cfg.hdv_nominal_acceleration_mps2, cfg.maximum_speed_mps)
                clear = _travel(s_o + b_o + length - u.s, u.speed, cfg.hdv_nominal_acceleration_mps2, cfg.maximum_speed_mps)
            if arrive < _HORIZON_CAP_S:
                count += 1
                first = min(first, max(0.0, arrive))
                stream_end = max(stream_end, min(_HORIZON_CAP_S, clear))
            break
    state = controller.state_by_vehicle.get(other.vehicle_id)
    movement = str(conn.movement)
    approach, turn = movement[:1], movement[-1:]
    return np.asarray(
        (
            d_enter,
            d_clear,
            other.speed,
            other.acceleration,
            conn.hold_point - other.s,
            float(other.inside),
            min(_HORIZON_CAP_S, start - now),
            min(_HORIZON_CAP_S, end - now),
            min(_HORIZON_CAP_S, _travel(d_enter, other.speed, cfg.hdv_nominal_acceleration_mps2, cfg.maximum_speed_mps)),
            leader_gap,
            leader_speed,
            leader_stopped,
            leader_icv,
            float(queue),
            float(getattr(state, "waiting_time", 0.0) or 0.0),
            float(count),
            first,
            stream_end,
            float(merge),
            float(getattr(other, "speed_factor", 1.0)),
            float(approach == "E"),
            float(approach == "W"),
            float(approach == "N"),
            float(approach == "S"),
            float(turn == "L"),
            float(turn == "S"),
            float(turn == "R"),
        ),
        dtype=np.float32,
    )


class OccupancyQuantileModel:
    """Numpy forward pass of the trained quantile MLP."""

    def __init__(self, path: Path):
        path = Path(path)
        data = np.load(path)
        meta = json.loads((path.with_suffix(".json")).read_text(encoding="utf-8"))
        if tuple(meta["features"]) != FEATURE_NAMES:
            raise ValueError("occupancy model feature contract mismatch")
        self.meta = meta
        self.quantiles = tuple(float(q) for q in meta["quantiles"])
        self.mean = data["mean"]
        self.scale = data["scale"]
        self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(int(meta["layers"]))]
        # conformal[target] = {quantile: additive offset in seconds}; the
        # group-conditional table overrides it for calibrated regimes.
        self.conformal = {
            target: {float(q): float(v) for q, v in offsets.items()}
            for target, offsets in meta.get("conformal", {}).items()
        }
        self._onehot = [i for i, n in enumerate(FEATURE_NAMES) if n.startswith(("approach_", "turn_"))]
        self._continuous = [i for i in range(len(FEATURE_NAMES)) if i not in self._onehot]
        movements = meta.get("support_movements")
        self._movements = None if movements is None else {frozenset(m) for m in movements}
        self._low = np.asarray(meta["support_low"], np.float32) if "support_low" in meta else None
        self._high = np.asarray(meta["support_high"], np.float32) if "support_high" in meta else None
        self.conformal_groups = {
            group: {
                target: {float(q): float(v) for q, v in offsets.items()}
                for target, offsets in table.items()
            }
            for group, table in meta.get("conformal_groups", {}).items()
        }

    def in_support(self, features: np.ndarray) -> bool:
        """True when the input lies inside the training support."""

        f = np.ravel(features)
        active = {FEATURE_NAMES[i] for i in self._onehot if f[i] > 0.5}
        if self._movements is not None and frozenset(active) not in self._movements:
            return False
        if self._low is None:
            return True
        continuous = self._continuous
        return bool(np.all(f[continuous] >= self._low[continuous]) and np.all(f[continuous] <= self._high[continuous]))

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Return array [n, 2, Q] of times (s) for (enter, clear)."""

        x = (np.atleast_2d(features) - self.mean) / self.scale
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0.0) + 0.01 * np.minimum(x, 0.0)
        n = x.shape[0]
        q = len(self.quantiles)
        x = x.reshape(n, 2, q)
        # Monotone quantiles: first value free, then softplus increments.
        increments = np.log1p(np.exp(-np.abs(x[:, :, 1:]))) + np.maximum(x[:, :, 1:], 0.0)
        return np.concatenate((x[:, :, :1], x[:, :, :1] + np.cumsum(increments, axis=2)), axis=2)

    def bound(self, features: np.ndarray, target: str, quantile: float) -> float:
        k = self.quantiles.index(float(quantile))
        t = 0 if target == "enter" else 1
        value = float(self.predict(features)[0, t, k])
        return value + self.offset(features, target, quantile)

    def offset(self, features: np.ndarray, target: str, quantile: float) -> float:
        table = self.conformal_groups.get(regime(np.ravel(features)), self.conformal)
        return table.get(target, {}).get(float(quantile), self.conformal.get(target, {}).get(float(quantile), 0.0))


__all__ = ["FEATURE_NAMES", "TARGETS", "OccupancyQuantileModel", "hdv_context_features", "regime"]
