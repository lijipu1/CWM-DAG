"""World-model head: will a yielding HDV take the gap in front of an ICV?

At an unsignalized priority junction a minor-road HDV legally yields to a
major-road ICV, but its gap acceptance depends on how that ICV approaches:
an ICV that slows down for its own gap looks far away in time, and the HDV
may enter first.  The planner then has to deviate from a plan that lower
priority ICVs were certified against.  This module defines the
action-conditioned features (the ICV's planned arrival is an input) and the
numpy classifier used online.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

YIELD_FEATURE_NAMES = (
    "hdv_hold_gap_m",
    "hdv_d_conflict_m",
    "hdv_speed_mps",
    "hdv_accel_mps2",
    "hdv_waiting_s",
    "hdv_physical_reach_s",
    "icv_d_conflict_m",
    "icv_speed_mps",
    "icv_accel_mps2",
    "icv_planned_arrival_s",
    "icv_planned_clear_s",
    "icv_free_arrival_s",
    "icv_constant_speed_arrival_s",
    "icv_plan_entry_speed_mps",
    "icv_certified",
    "merge",
    "hdv_minor",
    "hdv_turn_L",
    "hdv_turn_S",
    "hdv_turn_R",
    "icv_turn_L",
    "icv_turn_S",
    "icv_turn_R",
)
_CAP = 40.0
APPROACH_LIMIT_M = 40.0


def _travel(distance: float, v0: float, a: float, vmax: float) -> float:
    if distance <= 0.0:
        return 0.0
    v0 = max(0.0, min(v0, vmax))
    t_acc = (vmax - v0) / a
    d_acc = v0 * t_acc + 0.5 * a * t_acc * t_acc
    if distance <= d_acc:
        return (-v0 + math.sqrt(v0 * v0 + 2.0 * a * distance)) / a
    return t_acc + (distance - d_acc) / vmax


def pair_features(controller: Any, hdv: Any, icv: Any, plan: Any, point: tuple, now: float) -> np.ndarray:
    cfg = controller.gap_config
    s_h, s_i, merge, b_h, b_i = point
    length = cfg.vehicle_length_m
    d_h = s_h - b_h - hdv.s
    d_i = s_i - b_i - icv.s
    state = controller.state_by_vehicle.get(hdv.vehicle_id)
    hm, im = str(hdv.connection.movement), str(icv.connection.movement)
    return np.asarray(
        (
            hdv.connection.hold_point - hdv.s,
            d_h,
            hdv.speed,
            hdv.acceleration,
            float(getattr(state, "waiting_time", 0.0) or 0.0),
            min(_CAP, _travel(d_h, hdv.speed, cfg.hdv_max_acceleration_mps2, cfg.maximum_speed_mps)),
            d_i,
            icv.speed,
            icv.acceleration,
            min(_CAP, plan.time_at(s_i - b_i, now, icv) - now),
            min(_CAP, plan.time_at(s_i + b_i + length, now, icv) - now),
            min(_CAP, _travel(d_i, icv.speed, cfg.icv_plan_acceleration_mps2, cfg.maximum_speed_mps)),
            min(_CAP, d_i / max(icv.speed, 0.1)),
            plan.entry_speed,
            float(icv.vehicle_id in controller.certified),
            float(merge),
            float(hm[:1] in ("N", "S")),
            float(hm[-1:] == "L"),
            float(hm[-1:] == "S"),
            float(hm[-1:] == "R"),
            float(im[-1:] == "L"),
            float(im[-1:] == "S"),
            float(im[-1:] == "R"),
        ),
        dtype=np.float32,
    )


def yielding_pairs(controller: Any, vehicles: Mapping[str, Any]):
    """(hdv, icv, plan, first shared point) for HDVs that must yield to an ICV."""

    geometry = controller.geometry
    cfg = controller.gap_config
    length = cfg.vehicle_length_m
    for hdv in vehicles.values():
        if hdv.vehicle_type == "ICV" or hdv.inside:
            continue
        if not 0.0 <= hdv.connection.hold_point - hdv.s <= APPROACH_LIMIT_M:
            continue
        for icv in vehicles.values():
            if icv.vehicle_type != "ICV":
                continue
            plan = controller.plans.get(icv.vehicle_id)
            if plan is None or not geometry.yields(hdv.connection, icv.connection):
                continue
            points = geometry.conflicts.get((hdv.connection.from_lane, icv.connection.from_lane))
            if not points:
                continue
            for point in points:
                s_h, s_i, _m, b_h, b_i = point
                if s_h - b_h < hdv.s or icv.s > s_i - b_i:
                    continue
                yield hdv, icv, plan, point
                break


def yield_pair_rows(controller: Any, vehicles: Mapping[str, Any], now: float) -> list[tuple]:
    rows = []
    for hdv, icv, plan, point in yielding_pairs(controller, vehicles):
        s_h, s_i, _m, b_h, b_i = point
        features = pair_features(controller, hdv, icv, plan, point, now)
        rows.append(
            (round(now, 1), hdv.vehicle_id, icv.vehicle_id, round(s_h - b_h, 2), round(s_i - b_i, 2))
            + tuple(round(float(f), 3) for f in features)
        )
    return rows


class YieldModel:
    """Numpy logistic MLP: P(HDV enters the shared point before the ICV)."""

    def __init__(self, path: Path):
        path = Path(path)
        data = np.load(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if tuple(meta["features"]) != YIELD_FEATURE_NAMES:
            raise ValueError("yield model feature contract mismatch")
        self.meta = meta
        self.mean, self.scale = data["mean"], data["scale"]
        self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(int(meta["layers"]))]
        self.temperature = float(meta.get("temperature", 1.0))

    def probability(self, features: np.ndarray) -> np.ndarray:
        x = (np.atleast_2d(features) - self.mean) / self.scale
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0.0) + 0.01 * np.minimum(x, 0.0)
        return 1.0 / (1.0 + np.exp(-x[:, 0] / self.temperature))


__all__ = ["YIELD_FEATURE_NAMES", "YieldModel", "pair_features", "yield_pair_rows", "yielding_pairs"]
