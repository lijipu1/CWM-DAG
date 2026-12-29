from __future__ import annotations

from collections.abc import Sequence

import numpy as np


JOINT_GRAPH_SCHEDULE_MAXIMUM_VEHICLES = 12
JOINT_GRAPH_SCHEDULE_MAXIMUM_COMMITMENT_SECONDS = 10.0
JOINT_GRAPH_SCHEDULE_NODE_FEATURES = (
    "affected_by_schedule",
    "held_during_commitment",
    "wave_precedence",
    "wave_parallel_size",
    "first_wave",
)
JOINT_GRAPH_SCHEDULE_CONTEXT_FEATURES = (
    "graph_schedule_active",
    "strategy_parallel_throughput",
    "strategy_parallel_fair",
    "strategy_parallel_actor",
    "affected_vehicle_fraction",
    "committed_vehicle_fraction",
    "wave_count_fraction",
    "first_wave_size_fraction",
    "maximum_wave_size_fraction",
    "maximum_parallelism_fraction",
    "commitment_horizon_fraction",
)
JOINT_GRAPH_SCHEDULE_NODE_DIMENSION = len(JOINT_GRAPH_SCHEDULE_NODE_FEATURES)
JOINT_GRAPH_SCHEDULE_CONTEXT_DIMENSION = len(
    JOINT_GRAPH_SCHEDULE_CONTEXT_FEATURES
)

_BASE_STRATEGIES = frozenset(("actor_base", "base_actor"))
_GRAPH_STRATEGY_INDEX = {
    "graph_parallel_throughput": 1,
    "graph_parallel_fair": 2,
    "graph_parallel_actor": 3,
}
_TIMING_STRATEGIES = frozenset(
    (
        "actor_kinematic_eta",
        "actor_kinematic_eta_fast",
        "actor_service_age_eta",
    )
)


def encode_joint_graph_schedule_features(
    *,
    slot_vehicle_ids: Sequence[str | None],
    strategy: str,
    commitment_vehicle_ids: Sequence[str] = (),
    coordination_waves: Sequence[Sequence[str]] = (),
    commitment_seconds: float = 0.0,
    maximum_vehicles: int = JOINT_GRAPH_SCHEDULE_MAXIMUM_VEHICLES,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode the closed-loop behavior attached to a graph candidate.

    The projected plan condition describes only the first decision. These
    features additionally state which intents remain fixed during the rolling
    commitment window, so offline outcomes and online Critic inputs share the
    same causal action semantics.
    """

    slots = tuple("" if value is None else str(value) for value in slot_vehicle_ids)
    if len(slots) != 64:
        raise ValueError("Graph schedule encoding requires 64 stable scene slots.")
    present_ids = tuple(value for value in slots if value)
    if len(present_ids) != len(set(present_ids)):
        raise ValueError("Graph schedule scene slots contain duplicate vehicles.")
    if maximum_vehicles <= 0:
        raise ValueError("Graph schedule maximum vehicle count must be positive.")
    if commitment_seconds < 0.0:
        raise ValueError("Graph schedule commitment horizon cannot be negative.")

    waves = tuple(tuple(str(value) for value in wave) for wave in coordination_waves)
    flattened = tuple(value for wave in waves for value in wave)
    committed = tuple(str(value) for value in commitment_vehicle_ids)
    if len(flattened) != len(set(flattened)):
        raise ValueError("Graph schedule assigns a vehicle to multiple waves.")
    if len(committed) != len(set(committed)):
        raise ValueError("Graph schedule commitment contains duplicate vehicles.")
    unknown = (set(flattened) | set(committed)) - set(present_ids)
    if unknown:
        raise ValueError(
            f"Graph schedule references vehicles outside stable slots: {sorted(unknown)}"
        )

    schedule_active = bool(waves or committed)
    if not schedule_active:
        if commitment_seconds > 0.0:
            raise ValueError("Candidate without graph waves cannot have a commitment.")
    elif strategy in _BASE_STRATEGIES:
        raise ValueError("Actor-base candidate cannot carry a graph commitment.")
    elif strategy in _GRAPH_STRATEGY_INDEX:
        if not waves or not committed or commitment_seconds <= 0.0:
            raise ValueError("Graph candidate lacks its closed-loop schedule contract.")
        if set(flattened) != set(committed):
            raise ValueError("Graph waves and commitment vehicle set are inconsistent.")
    elif strategy in _TIMING_STRATEGIES:
        if waves or not committed or commitment_seconds <= 0.0:
            raise ValueError("Timing candidate has an invalid commitment contract.")
    elif schedule_active:
        raise ValueError(f"Unsupported graph Critic strategy: {strategy}")

    node = np.zeros((64, JOINT_GRAPH_SCHEDULE_NODE_DIMENSION), np.float32)
    slot_by_id = {vehicle_id: index for index, vehicle_id in enumerate(slots) if vehicle_id}
    committed_set = set(committed)
    wave_count = len(waves)
    for wave_index, wave in enumerate(waves):
        wave_size = len(wave)
        if wave_size <= 0:
            raise ValueError("Graph schedule contains an empty coordination wave.")
        precedence = 1.0 - wave_index / max(wave_count - 1, 1)
        for vehicle_id in wave:
            index = slot_by_id[vehicle_id]
            node[index] = (
                1.0,
                float(vehicle_id in committed_set),
                precedence,
                min(float(wave_size) / maximum_vehicles, 1.0),
                float(wave_index == 0),
            )
    if strategy in _TIMING_STRATEGIES:
        parallelism = min(float(len(committed)) / maximum_vehicles, 1.0)
        for vehicle_id in committed:
            node[slot_by_id[vehicle_id]] = (1.0, 1.0, 1.0, parallelism, 1.0)

    context = np.zeros(JOINT_GRAPH_SCHEDULE_CONTEXT_DIMENSION, np.float32)
    if schedule_active:
        sizes = tuple(len(wave) for wave in waves) or (len(committed),)
        affected_count = len(flattened) or len(committed)
        effective_wave_count = len(waves) or 1
        context[0] = 1.0
        if strategy in _GRAPH_STRATEGY_INDEX:
            context[_GRAPH_STRATEGY_INDEX[strategy]] = 1.0
        context[4:] = (
            min(float(affected_count) / maximum_vehicles, 1.0),
            min(float(len(committed)) / maximum_vehicles, 1.0),
            min(float(effective_wave_count) / maximum_vehicles, 1.0),
            min(float(sizes[0]) / maximum_vehicles, 1.0),
            min(float(max(sizes)) / maximum_vehicles, 1.0),
            min(float(max(sizes)) / max(affected_count, 1), 1.0),
            min(
                float(commitment_seconds)
                / JOINT_GRAPH_SCHEDULE_MAXIMUM_COMMITMENT_SECONDS,
                1.0,
            ),
        )
    return node, context
