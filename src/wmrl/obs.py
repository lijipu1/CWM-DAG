"""Vehicle-token observations for the RL policy and the world model.

One token per vehicle in the prediction zone (ICV, handed-back ICV, HDV),
sorted by distance to the stop line and capped at ``MAX_TOKENS``.  Features
are online observables plus the teacher planner's previous-step plan and the
NCF (boundary-record) prediction; no native result is used.  Movement
conflict and statutory-yield relations are static matrices over the twelve
movements, built once from the junction geometry.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

MAX_TOKENS = 96
# Fixed physical contract of the entity-model training/arrival datasets.
CONTROL_ZONE_M = 150.0
PREDICTION_ZONE_M = 260.0
APPROACHES = "NSEW"
TURNS = "LSR"
MOVES = [a + "_" + t for a in APPROACHES for t in TURNS]
RL_FEATURES = (
    [f"mv_{m}" for m in MOVES]
    + ["is_icv", "is_native_icv", "is_hdv", "distance", "speed", "accel", "inside", "two_stage",
       "plan_delay", "planned", "certified", "committed", "promoted", "ncf_overdue", "ncf_known",
       "time_in_zone", "rl_p_prev", "rl_delay_prev"]
)
N_FEATURES = len(RL_FEATURES)
_IDX = {name: i for i, name in enumerate(RL_FEATURES)}


def validate_model_zones(config):
    """Reject an incompatible observation contract, including path semantics."""
    if config.get('connection_mapping', 'legacy_index_v1') != 'legacy_index_v1':
        raise ValueError('Current entity models require legacy_index_v1 replay; topology replay needs a separately trained and audited model')
    for name, expected in (('control_zone_m', CONTROL_ZONE_M), ('prediction_zone_m', PREDICTION_ZONE_M)):
        if name in config and not np.isclose(float(config[name]), expected, rtol=0, atol=1e-6):
            raise ValueError(f'Entity model {name} contract is {expected}, received {config[name]}')


def movement_relations(geometry: Any) -> tuple[np.ndarray, np.ndarray]:
    """(conflict[12,12], yields[12,12]) from the junction geometry."""

    conflict = np.zeros((len(MOVES), len(MOVES)), np.float32)
    yields = np.zeros((len(MOVES), len(MOVES)), np.float32)
    for i, mi in enumerate(MOVES):
        for j, mj in enumerate(MOVES):
            if i == j:
                continue
            for ci in geometry.by_movement.get(mi, []):
                for cj in geometry.by_movement.get(mj, []):
                    if (ci.from_lane, cj.from_lane) in geometry.conflicts:
                        conflict[i, j] = 1.0
                    if geometry.yields(ci, cj) and not geometry.yields(cj, ci):
                        yields[i, j] = 1.0
    return conflict, yields


def build_tokens(controller: Any, vehicles: Mapping[str, Any], now: float) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Return (tokens[MAX_TOKENS, F], mask[MAX_TOKENS], ids, mv_index[MAX_TOKENS])."""

    ordered = sorted(vehicles.values(), key=lambda v: (0.0 if v.inside else v.distance, v.vehicle_id))[:MAX_TOKENS]
    x = np.zeros((MAX_TOKENS, N_FEATURES), np.float32)
    mask = np.zeros(MAX_TOKENS, bool)
    mv_index = np.full(MAX_TOKENS, -1, np.int32)
    ids: list[str] = []
    plans = controller.last_plans
    ncf_rec = controller.ncf_ctx.rec if controller.ncf_ctx is not None else {}
    for k, v in enumerate(ordered):
        vid = v.vehicle_id
        ids.append(vid)
        mask[k] = True
        mv = v.connection.movement
        if mv in MOVES:
            x[k, MOVES.index(mv)] = 1.0
            mv_index[k] = MOVES.index(mv)
        x[k, _IDX["is_icv"]] = float(v.vehicle_type == "ICV")
        x[k, _IDX["is_native_icv"]] = float(v.vehicle_type == "NATIVE_ICV")
        x[k, _IDX["is_hdv"]] = float(v.vehicle_type not in ("ICV", "NATIVE_ICV"))
        x[k, _IDX["distance"]] = min(v.distance, PREDICTION_ZONE_M) / 100.0
        x[k, _IDX["speed"]] = v.speed / 14.0
        x[k, _IDX["accel"]] = max(-4.5, min(3.0, v.acceleration)) / 3.0
        x[k, _IDX["inside"]] = float(v.inside)
        x[k, _IDX["two_stage"]] = float(v.connection.hold_point > 0.0)
        plan = plans.get(vid)
        if plan is not None:
            x[k, _IDX["planned"]] = 1.0
            x[k, _IDX["plan_delay"]] = min(30.0, max(0.0, plan.entry_time - plan.free_flow_entry_time)) / 10.0
            deadline = controller.ncf_deadline.get(vid)
            if deadline is not None and math.isfinite(deadline):
                x[k, _IDX["ncf_known"]] = 1.0
                x[k, _IDX["ncf_overdue"]] = max(-30.0, min(30.0, plan.entry_time - deadline)) / 10.0
        x[k, _IDX["certified"]] = float(vid in controller.certified)
        x[k, _IDX["committed"]] = float(v.vehicle_type == "ICV" and controller._committed(v))
        x[k, _IDX["promoted"]] = float(vid in controller.promotions)
        rec = ncf_rec.get(vid)
        if rec is not None:
            x[k, _IDX["time_in_zone"]] = min(120.0, now - rec[0]) / 60.0
        x[k, _IDX["rl_p_prev"]] = controller.rl_priority.get(vid, 0.0)
        x[k, _IDX["rl_delay_prev"]] = controller.rl_delay.get(vid, 0.0) / 3.0
    return x, mask, ids, mv_index
