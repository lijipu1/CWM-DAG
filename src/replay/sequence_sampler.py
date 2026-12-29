from __future__ import annotations

from dataclasses import dataclass
from random import Random

from src.replay.vehicle_transition import VehicleTransition


@dataclass(frozen=True)
class SequenceSampler:
    transitions: list[VehicleTransition]
    sequence_length: int
    seed: int = 0

    def __post_init__(self) -> None:
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")

    def sequences(self) -> list[list[VehicleTransition]]:
        grouped: dict[tuple[str, str], list[VehicleTransition]] = {}
        for transition in self.transitions:
            grouped.setdefault((transition.episode_id, transition.segment_id), []).append(transition)
        sequences: list[list[VehicleTransition]] = []
        for group in grouped.values():
            ordered = sorted(group, key=lambda item: item.timestep)
            for start in range(0, max(0, len(ordered) - self.sequence_length + 1)):
                sequence = ordered[start : start + self.sequence_length]
                _validate_sequence(sequence)
                sequences.append(sequence)
        return sequences

    def sample(self, count: int) -> list[list[VehicleTransition]]:
        sequences = self.sequences()
        rng = Random(self.seed)
        if count >= len(sequences):
            return sequences
        return rng.sample(sequences, count)


def _validate_sequence(sequence: list[VehicleTransition]) -> None:
    episodes = {transition.episode_id for transition in sequence}
    segments = {transition.segment_id for transition in sequence}
    if len(episodes) != 1:
        raise ValueError("Sequence crosses episode boundary.")
    if len(segments) != 1:
        raise ValueError("Sequence crosses segment boundary.")
