from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from random import Random
from typing import Callable

from src.replay.sequence_sampler import SequenceSampler
from src.replay.vehicle_transition import VehicleTransition


StratumKey = tuple[str, str]


@dataclass(frozen=True)
class StratifiedSequenceSampler:
    transitions: list[VehicleTransition]
    sequence_length: int
    seed: int = 0

    def sample(
        self,
        *,
        count: int,
        mode: str = "true_distribution",
        strata: tuple[str, ...] = ("tactical_action",),
    ) -> list[list[VehicleTransition]]:
        sequences = SequenceSampler(self.transitions, self.sequence_length, self.seed).sequences()
        if mode == "true_distribution" or count >= len(sequences):
            return sequences[:count]
        if mode != "balanced":
            raise ValueError("mode must be true_distribution or balanced")
        grouped: dict[tuple[str, ...], list[list[VehicleTransition]]] = defaultdict(list)
        for sequence in sequences:
            grouped[_key(sequence[0], strata)].append(sequence)
        rng = Random(self.seed)
        per_group = max(1, count // max(len(grouped), 1))
        result: list[list[VehicleTransition]] = []
        for group_sequences in grouped.values():
            shuffled = list(group_sequences)
            rng.shuffle(shuffled)
            result.extend(shuffled[:per_group])
        if len(result) < count:
            leftovers = [seq for seq in sequences if seq not in result]
            rng.shuffle(leftovers)
            result.extend(leftovers[: count - len(result)])
        return result[:count]

    def distribution(self, strata: tuple[str, ...] = ("tactical_action",)) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for transition in self.transitions:
            counts["|".join(_key(transition, strata))] += 1
        return dict(counts)


def _key(transition: VehicleTransition, strata: tuple[str, ...]) -> tuple[str, ...]:
    values = []
    for item in strata:
        if item == "completed_or_truncated":
            values.append("completed" if transition.terminated else "truncated" if transition.truncated else "active")
        else:
            values.append(str(getattr(transition, item)))
    return tuple(values)
